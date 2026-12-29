import Foundation
import Metal

// ============================================================================
// metal-radiance-cascades: Real 2D Radiance Cascades (Sannikov) GI in Metal
// Compares Standard RC vs. Bilinear-Fix RC vs. 1024/4096 SPP Monte Carlo Ref
// ============================================================================

struct RCUniforms {
    var width: UInt32
    var height: UInt32
    var cascadeIdx: UInt32
    var numCascades: UInt32
    var useBilinearFix: UInt32
    var sceneMode: UInt32
    var spp: UInt32
    var batchOffset: UInt32
    var baseInterval: Float
    var pad0: Float = 0.0
    var pad1: Float = 0.0
    var pad2: Float = 0.0
}

func round4(_ x: Double) -> Double { (x * 10000.0).rounded() / 10000.0 }
func round6(_ x: Double) -> Double { (x * 1000000.0).rounded() / 1000000.0 }

final class MetalRadianceCascadesEngine {
    let device: MTLDevice
    let queue: MTLCommandQueue
    let rcMergePipe: MTLComputePipelineState
    let rcResolvePipe: MTLComputePipelineState
    let mcRefPipe: MTLComputePipelineState

    let width: Int = 256
    let height: Int = 256
    let numCascades: Int = 5
    let baseInterval: Float = 1.5

    let cascadeTexA: MTLTexture
    let cascadeTexB: MTLTexture

    init(device: MTLDevice, queue: MTLCommandQueue, shaderPath: String) throws {
        self.device = device
        self.queue = queue
        let src = try String(contentsOfFile: shaderPath, encoding: .utf8)
        let lib = try device.makeLibrary(source: src, options: nil)
        func pipe(_ name: String) throws -> MTLComputePipelineState {
            guard let fn = lib.makeFunction(name: name) else {
                throw NSError(domain: "MetalRC", code: 1, userInfo: [NSLocalizedDescriptionKey: "Missing kernel \(name)"])
            }
            return try device.makeComputePipelineState(function: fn)
        }
        self.rcMergePipe = try pipe("rc_compute_and_merge_cascade")
        self.rcResolvePipe = try pipe("rc_resolve_output")
        self.mcRefPipe = try pipe("mc_reference_accumulate")

        // Constant-size 512x512 RGBA32F ping-pong cascade textures (4 MB each = 8 MB VRAM)
        let desc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .rgba32Float, width: width * 2, height: height * 2, mipmapped: false
        )
        desc.usage = [.shaderRead, .shaderWrite]
        desc.storageMode = .private
        self.cascadeTexA = device.makeTexture(descriptor: desc)!
        self.cascadeTexB = device.makeTexture(descriptor: desc)!
    }

    func runRadianceCascades(useBilinearFix: Bool, sceneMode: UInt32) -> (field: [SIMD4<Float>], gpuMs: Double, wallMs: Double) {
        let count = width * height
        let outBuf = device.makeBuffer(length: count * MemoryLayout<SIMD4<Float>>.stride, options: .storageModeShared)!
        let tg = MTLSize(width: 16, height: 16, depth: 1)
        let atlasGrid = MTLSize(width: (width * 2 + 15) / 16, height: (height * 2 + 15) / 16, depth: 1)
        let outGrid = MTLSize(width: (width + 15) / 16, height: (height + 15) / 16, depth: 1)

        let t0 = CFAbsoluteTimeGetCurrent()
        let cmd = queue.makeCommandBuffer()!

        var readTex = cascadeTexA
        var writeTex = cascadeTexB

        // Top-down cascade evaluation & merge: c = numCascades-1 down to 0
        for c in stride(from: numCascades - 1, through: 0, by: -1) {
            var u = RCUniforms(
                width: UInt32(width), height: UInt32(height),
                cascadeIdx: UInt32(c), numCascades: UInt32(numCascades),
                useBilinearFix: useBilinearFix ? 1 : 0, sceneMode: sceneMode,
                spp: 0, batchOffset: 0, baseInterval: baseInterval
            )
            if let enc = cmd.makeComputeCommandEncoder() {
                enc.setComputePipelineState(rcMergePipe)
                enc.setTexture(readTex, index: 0)
                enc.setTexture(writeTex, index: 1)
                enc.setBytes(&u, length: MemoryLayout<RCUniforms>.stride, index: 0)
                enc.dispatchThreadgroups(atlasGrid, threadsPerThreadgroup: tg)
                enc.endEncoding()
            }
            swap(&readTex, &writeTex)
        }

        // Resolve cascade 0 (now in `readTex`) -> 256x256 output radiance buffer
        var uRes = RCUniforms(
            width: UInt32(width), height: UInt32(height),
            cascadeIdx: 0, numCascades: UInt32(numCascades),
            useBilinearFix: useBilinearFix ? 1 : 0, sceneMode: sceneMode,
            spp: 0, batchOffset: 0, baseInterval: baseInterval
        )
        if let enc = cmd.makeComputeCommandEncoder() {
            enc.setComputePipelineState(rcResolvePipe)
            enc.setTexture(readTex, index: 0)
            enc.setBuffer(outBuf, offset: 0, index: 0)
            enc.setBytes(&uRes, length: MemoryLayout<RCUniforms>.stride, index: 1)
            enc.dispatchThreadgroups(outGrid, threadsPerThreadgroup: tg)
            enc.endEncoding()
        }

        cmd.commit()
        cmd.waitUntilCompleted()
        let wallMs = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
        let gpuMs = (cmd.gpuEndTime > cmd.gpuStartTime) ? (cmd.gpuEndTime - cmd.gpuStartTime) * 1000.0 : wallMs

        let ptr = outBuf.contents().bindMemory(to: SIMD4<Float>.self, capacity: count)
        return (Array(UnsafeBufferPointer(start: ptr, count: count)), gpuMs, wallMs)
    }

    func runMonteCarloReference(spp: UInt32, sceneMode: UInt32) -> (field: [SIMD4<Float>], gpuMs: Double, wallMs: Double) {
        let count = width * height
        let outBuf = device.makeBuffer(length: count * MemoryLayout<SIMD4<Float>>.stride, options: .storageModeShared)!
        let tg = MTLSize(width: 16, height: 16, depth: 1)
        let outGrid = MTLSize(width: (width + 15) / 16, height: (height + 15) / 16, depth: 1)

        var totalGpuMs = 0.0
        var totalWallMs = 0.0
        let batchStep: UInt32 = 256
        var offset: UInt32 = 0

        // Dispatch in 256-SPP command buffers to avoid macOS GPU watchdog timeouts on 4096 SPP
        while offset < spp {
            var u = RCUniforms(
                width: UInt32(width), height: UInt32(height),
                cascadeIdx: 0, numCascades: UInt32(numCascades),
                useBilinearFix: 0, sceneMode: sceneMode,
                spp: spp, batchOffset: offset, baseInterval: baseInterval
            )
            let t0 = CFAbsoluteTimeGetCurrent()
            let cmd = queue.makeCommandBuffer()!
            if let enc = cmd.makeComputeCommandEncoder() {
                enc.setComputePipelineState(mcRefPipe)
                enc.setBuffer(outBuf, offset: 0, index: 0)
                enc.setBytes(&u, length: MemoryLayout<RCUniforms>.stride, index: 1)
                enc.dispatchThreadgroups(outGrid, threadsPerThreadgroup: tg)
                enc.endEncoding()
            }
            cmd.commit()
            cmd.waitUntilCompleted()
            let wMs = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
            let gMs = (cmd.gpuEndTime > cmd.gpuStartTime) ? (cmd.gpuEndTime - cmd.gpuStartTime) * 1000.0 : wMs
            totalWallMs += wMs
            totalGpuMs += gMs
            offset += batchStep
        }

        let ptr = outBuf.contents().bindMemory(to: SIMD4<Float>.self, capacity: count)
        return (Array(UnsafeBufferPointer(start: ptr, count: count)), totalGpuMs, totalWallMs)
    }
}

// ============================================================================
// QUANTITATIVE IMAGE & LIGHT-LEAK METRICS
// ============================================================================

struct FieldMetrics {
    let rmseFull: Double
    let psnrFullDb: Double
    let maeFull: Double
    let thinWallUmbraRMSE: Double
    let thinWallUmbraMaxLeak: Double
    let thinWallUmbraMeanLum: Double
    let thinWallRefMeanLum: Double
    let litZoneMeanLum: Double
    let nanOrInfCount: Int
    let negCount: Int
}

func computeFieldMetrics(test: [SIMD4<Float>], ref: [SIMD4<Float>], width: Int, height: Int) -> FieldMetrics {
    var sumSq = 0.0
    var sumAbs = 0.0
    var maxRefVal = 0.0
    var nanInf = 0
    var negCnt = 0

    // Thin-wall umbra pocket immediately behind vertical baffle wall (x in [92, 126], y in [94, 162])
    var leakSumSq = 0.0
    var leakMax = 0.0
    var leakCount = 0
    var umbraTestLum = 0.0
    var umbraRefLum = 0.0

    // Unoccluded lit zone directly in front of amber bar (x in [58, 76], y in [100, 156])
    var litTestLum = 0.0
    var litCount = 0

    for y in 0..<height {
        for x in 0..<width {
            let idx = y * width + x
            let a = test[idx]
            let b = ref[idx]
            let vals = [a.x, a.y, a.z]
            for v in vals {
                if v.isNaN || v.isInfinite { nanInf += 1 }
                if v < -1e-5 { negCnt += 1 }
            }
            // Tone-compressed / clamped [0, 4] MSE & exact linear RMSE
            let dr = Double(a.x - b.x)
            let dg = Double(a.y - b.y)
            let db = Double(a.z - b.z)
            sumSq += (dr * dr + dg * dg + db * db) / 3.0
            sumAbs += (abs(dr) + abs(dg) + abs(db)) / 3.0
            maxRefVal = max(maxRefVal, Double(max(b.x, max(b.y, b.z))))

            let lumA = 0.2126 * Double(a.x) + 0.7152 * Double(a.y) + 0.0722 * Double(a.z)
            let lumB = 0.2126 * Double(b.x) + 0.7152 * Double(b.y) + 0.0722 * Double(b.z)

            if x >= 92 && x <= 126 && y >= 94 && y <= 162 {
                let err = (dr * dr + dg * dg + db * db) / 3.0
                leakSumSq += err
                leakMax = max(leakMax, max(abs(dr), max(abs(dg), abs(db))))
                umbraTestLum += lumA
                umbraRefLum += lumB
                leakCount += 1
            }
            if x >= 58 && x <= 76 && y >= 100 && y <= 156 {
                litTestLum += lumA
                litCount += 1
            }
        }
    }

    let n = Double(width * height)
    let rmse = sqrt(sumSq / n)
    let mae = sumAbs / n
    // Standard HDR PSNR using peak scene radiance (3.8)
    let peak = max(maxRefVal, 1.0)
    let psnr = rmse > 1e-12 ? 20.0 * log10(peak / rmse) : 99.0

    return FieldMetrics(
        rmseFull: rmse,
        psnrFullDb: psnr,
        maeFull: mae,
        thinWallUmbraRMSE: sqrt(leakSumSq / Double(max(leakCount, 1))),
        thinWallUmbraMaxLeak: leakMax,
        thinWallUmbraMeanLum: umbraTestLum / Double(max(leakCount, 1)),
        thinWallRefMeanLum: umbraRefLum / Double(max(leakCount, 1)),
        litZoneMeanLum: litTestLum / Double(max(litCount, 1)),
        nanOrInfCount: nanInf,
        negCount: negCnt
    )
}

func auditWhiteFurnace(_ field: [SIMD4<Float>]) -> [String: Any] {
    var sum = 0.0
    var maxErr = 0.0
    var nanInf = 0
    for px in field {
        for c in [px.x, px.y, px.z] {
            if c.isNaN || c.isInfinite { nanInf += 1; continue }
            sum += Double(c)
            maxErr = max(maxErr, abs(Double(c) - 1.0))
        }
    }
    let mean = sum / Double(field.count * 3)
    return [
        "expected_radiance": 1.0,
        "measured_mean_radiance": round6(mean),
        "max_abs_deviation": round6(maxErr),
        "nan_or_inf_count": nanInf
    ]
}

// ============================================================================
// MAIN CLI ENTRYPOINT
// ============================================================================

let args = CommandLine.arguments
let cwd = FileManager.default.currentDirectoryPath
let shaderPath = "\(cwd)/shaders/radiance_cascades.metal"

do {
    guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else {
        fputs("ERROR: No Metal GPU device available.\n", stderr)
        exit(1)
    }

    var outBenchPath = "\(cwd)/benchmarks.json"
    var exportVerifyPath: String? = nil
    var i = 1
    while i < args.count {
        if args[i] == "--out", i + 1 < args.count {
            outBenchPath = args[i + 1]; i += 2
        } else if args[i] == "--export-verify", i + 1 < args.count {
            exportVerifyPath = args[i + 1]; i += 2
        } else if args[i] == "--benchmark" {
            i += 1
        } else if args[i] == "--help" || args[i] == "-h" {
            print("Usage: ./metal-radiance-cascades [--benchmark] [--out benchmarks.json] [--export-verify verify.bin]")
            exit(0)
        } else {
            fputs("Unknown argument: \(args[i])\n", stderr)
            exit(2)
        }
    }

    let engine = try MetalRadianceCascadesEngine(device: device, queue: queue, shaderPath: shaderPath)
    print("metal-radiance-cascades | GPU: \(device.name) | 256x256 output, 5 cascades (512x512 atlas)")

    // 1. White-furnace energy conservation tests (sceneMode = 1)
    let wfStd = engine.runRadianceCascades(useBilinearFix: false, sceneMode: 1)
    let wfFix = engine.runRadianceCascades(useBilinearFix: true, sceneMode: 1)
    let wfStdAudit = auditWhiteFurnace(wfStd.field)
    let wfFixAudit = auditWhiteFurnace(wfFix.field)
    print("  White Furnace | Standard RC mean=\(wfStdAudit["measured_mean_radiance"]!) maxErr=\(wfStdAudit["max_abs_deviation"]!) | Bilinear-Fix mean=\(wfFixAudit["measured_mean_radiance"]!) maxErr=\(wfFixAudit["max_abs_deviation"]!)")

    // 2. Ground-truth Monte Carlo references (1024 SPP & 4096 SPP)
    _ = engine.runMonteCarloReference(spp: 256, sceneMode: 0) // warmup
    let mc1024 = engine.runMonteCarloReference(spp: 1024, sceneMode: 0)
    let mc4096 = engine.runMonteCarloReference(spp: 4096, sceneMode: 0)
    print(String(format: "  MC Reference  | 1024 SPP: %.2f ms GPU (%.2f ms wall) | 4096 SPP: %.2f ms GPU (%.2f ms wall)",
                 mc1024.gpuMs, mc1024.wallMs, mc4096.gpuMs, mc4096.wallMs))

    // 3. Timed steady-state Radiance Cascades benchmarks (20 timed runs after 3 warmups)
    let timedRuns = 20
    var stdGpuTimes: [Double] = [], stdWallTimes: [Double] = []
    var fixGpuTimes: [Double] = [], fixWallTimes: [Double] = []
    var stdField: [SIMD4<Float>] = []
    var fixField: [SIMD4<Float>] = []

    for r in 0..<(timedRuns + 3) {
        let s = engine.runRadianceCascades(useBilinearFix: false, sceneMode: 0)
        let f = engine.runRadianceCascades(useBilinearFix: true, sceneMode: 0)
        if r >= 3 {
            stdGpuTimes.append(s.gpuMs); stdWallTimes.append(s.wallMs)
            fixGpuTimes.append(f.gpuMs); fixWallTimes.append(f.wallMs)
        }
        if r == timedRuns + 2 {
            stdField = s.field
            fixField = f.field
        }
    }
    stdGpuTimes.sort(); stdWallTimes.sort()
    fixGpuTimes.sort(); fixWallTimes.sort()
    let stdMedGpu = stdGpuTimes[stdGpuTimes.count / 2]
    let stdMedWall = stdWallTimes[stdWallTimes.count / 2]
    let fixMedGpu = fixGpuTimes[fixGpuTimes.count / 2]
    let fixMedWall = fixWallTimes[fixWallTimes.count / 2]

    // 4. Compare Standard RC, Bilinear-Fix RC, and 1024 SPP MC against 4096 SPP MC ground truth
    let mStd = computeFieldMetrics(test: stdField, ref: mc4096.field, width: engine.width, height: engine.height)
    let mFix = computeFieldMetrics(test: fixField, ref: mc4096.field, width: engine.width, height: engine.height)
    let mMc1024 = computeFieldMetrics(test: mc1024.field, ref: mc4096.field, width: engine.width, height: engine.height)

    let leakReductionPct = (1.0 - (mFix.thinWallUmbraRMSE / max(mStd.thinWallUmbraRMSE, 1e-9))) * 100.0
    let fullRmseReductionPct = (1.0 - (mFix.rmseFull / max(mStd.rmseFull, 1e-9))) * 100.0

    print(String(format: "  Standard RC   | %.3f ms GPU (%.1fx vs 4096 MC) | PSNR=%.2f dB | RMSE=%.4f | Thin-Wall Umbra RMSE=%.4f (max=%.4f)",
                 stdMedGpu, mc4096.gpuMs / stdMedGpu, mStd.psnrFullDb, mStd.rmseFull, mStd.thinWallUmbraRMSE, mStd.thinWallUmbraMaxLeak))
    print(String(format: "  Bilinear-Fix  | %.3f ms GPU (%.1fx vs 4096 MC) | PSNR=%.2f dB | RMSE=%.4f | Thin-Wall Umbra RMSE=%.4f (max=%.4f) | Leak RMSE -%.1f%%",
                 fixMedGpu, mc4096.gpuMs / fixMedGpu, mFix.psnrFullDb, mFix.rmseFull, mFix.thinWallUmbraRMSE, mFix.thinWallUmbraMaxLeak, leakReductionPct))
    print(String(format: "  MC 1024 SPP   | %.2f ms GPU | PSNR=%.2f dB | RMSE=%.4f vs 4096 SPP",
                 mc1024.gpuMs, mMc1024.psnrFullDb, mMc1024.rmseFull))

    let df = DateFormatter()
    df.locale = Locale(identifier: "en_US_POSIX")
    df.timeZone = TimeZone(secondsFromGMT: 0)
    df.dateFormat = "yyyy-MM-dd'T'HH:mm:ss'Z'"

    func packMetrics(_ m: FieldMetrics, gpuMs: Double, wallMs: Double) -> [String: Any] {
        return [
            "median_gpu_ms": round4(gpuMs),
            "median_wall_ms": round4(wallMs),
            "speedup_vs_mc_1024_gpu": round4(mc1024.gpuMs / max(gpuMs, 1e-6)),
            "speedup_vs_mc_4096_gpu": round4(mc4096.gpuMs / max(gpuMs, 1e-6)),
            "full_scene_rmse_vs_mc4096": round6(m.rmseFull),
            "full_scene_mae_vs_mc4096": round6(m.maeFull),
            "full_scene_psnr_db_vs_mc4096": round4(m.psnrFullDb),
            "thin_wall_umbra_rmse": round6(m.thinWallUmbraRMSE),
            "thin_wall_umbra_max_leak": round6(m.thinWallUmbraMaxLeak),
            "thin_wall_umbra_mean_luma": round6(m.thinWallUmbraMeanLum),
            "thin_wall_ref_mean_luma": round6(m.thinWallRefMeanLum),
            "lit_zone_mean_luma": round6(m.litZoneMeanLum),
            "shadow_attenuation_ratio": round6(m.thinWallUmbraMeanLum / max(m.litZoneMeanLum, 1e-9)),
            "nan_or_inf_count": m.nanOrInfCount,
            "negative_channel_count": m.negCount
        ]
    }

    let report: [String: Any] = [
        "benchmark_date_utc": df.string(from: Date()),
        "hardware": [
            "gpu_name": device.name,
            "is_low_power": device.isLowPower,
            "has_unified_memory": device.hasUnifiedMemory,
            "max_threads_per_threadgroup": device.maxThreadsPerThreadgroup.width
        ],
        "configuration": [
            "output_resolution": [engine.width, engine.height],
            "cascade_atlas_resolution": [engine.width * 2, engine.height * 2],
            "num_cascades": engine.numCascades,
            "rays_per_probe_by_cascade": [4, 16, 64, 256, 1024],
            "probe_spacing_px_by_cascade": [1, 2, 4, 8, 16],
            "base_interval_px": Double(engine.baseInterval),
            "ping_pong_vram_mb": 8.0,
            "timed_runs_per_rc_mode": timedRuns
        ],
        "white_furnace_energy_conservation": [
            "standard_rc": wfStdAudit,
            "bilinear_fix_rc": wfFixAudit
        ],
        "monte_carlo_reference": [
            "mc_1024_spp": [
                "gpu_ms": round4(mc1024.gpuMs),
                "wall_ms": round4(mc1024.wallMs),
                "rmse_vs_mc4096": round6(mMc1024.rmseFull),
                "psnr_db_vs_mc4096": round4(mMc1024.psnrFullDb)
            ],
            "mc_4096_spp": [
                "gpu_ms": round4(mc4096.gpuMs),
                "wall_ms": round4(mc4096.wallMs)
            ]
        ],
        "radiance_cascades_results": [
            "standard_rc": packMetrics(mStd, gpuMs: stdMedGpu, wallMs: stdMedWall),
            "bilinear_fix_rc": packMetrics(mFix, gpuMs: fixMedGpu, wallMs: fixMedWall),
            "bilinear_fix_delta": [
                "psnr_gain_db": round4(mFix.psnrFullDb - mStd.psnrFullDb),
                "full_scene_rmse_reduction_pct": round4(fullRmseReductionPct),
                "thin_wall_umbra_rmse_reduction_pct": round4(leakReductionPct),
                "thin_wall_max_leak_reduction_pct": round4((1.0 - mFix.thinWallUmbraMaxLeak / max(mStd.thinWallUmbraMaxLeak, 1e-9)) * 100.0),
                "gpu_time_overhead_ratio": round4(fixMedGpu / max(stdMedGpu, 1e-6))
            ]
        ]
    ]

    let jsonData = try JSONSerialization.data(withJSONObject: report, options: [.prettyPrinted, .sortedKeys])
    try jsonData.write(to: URL(fileURLWithPath: outBenchPath))
    print("Wrote \(outBenchPath)")

    if let vPath = exportVerifyPath {
        // Binary dump: 5 fields x 256x256 x 4 floats = 5 MB temp file (deleted by test_suite.py after audit)
        var blob = Data()
        blob.reserveCapacity(5 * engine.width * engine.height * 16)
        for arr in [wfStd.field, wfFix.field, stdField, fixField, mc4096.field] {
            arr.withUnsafeBytes { blob.append(contentsOf: $0) }
        }
        try blob.write(to: URL(fileURLWithPath: vPath))
        print("Wrote raw verification buffers \(vPath)")
    }
} catch {
    fputs("ERROR: \(error)\n", stderr)
    exit(1)
}
