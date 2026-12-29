#include <metal_stdlib>
using namespace metal;

// ============================================================================
// Real 2D Radiance Cascades (Alexander Sannikov) Global Illumination in Metal
//   - 5 Cascades (c = 0..4), 256x256 output (512x512 constant-size cascade Atlas)
//   - Branching factor 4 (4, 16, 64, 256, 1024 rays/probe; 1, 2, 4, 8, 16 px spacing)
//   - Standard Bilinear Merge vs. Bilinear-Fix Ray-Endpoint Merge
//   - Exact Brute-Force Stratified Monte Carlo GPU Ground Truth (1024 / 4096 SPP)
// ============================================================================

constant float TWO_PI = 6.2831853071795864769f;

struct RCUniforms {
    uint width;          // Scene & output width (256)
    uint height;         // Scene & output height (256)
    uint cascadeIdx;     // Active cascade c in [0, numCascades - 1]
    uint numCascades;    // 5
    uint useBilinearFix; // 0 = standard bilinear merge, 1 = bilinear-fix endpoint march
    uint sceneMode;      // 0 = emissive + thin-occluder studio scene, 1 = white-furnace energy test
    uint spp;            // Samples per pixel for Monte Carlo ground truth
    uint batchOffset;    // Sample offset for batched Monte Carlo accumulation
    float baseInterval;  // Base cascade-0 interval length in pixels (e.g. 1.5)
    float pad0;
    float pad1;
    float pad2;
};

// ============================================================================
// SHARED DETERMINISTIC 2D ANALYTIC SDF SCENE (EMITTERS + THIN/THICK OCCLUDERS)
// ============================================================================

inline float sdBox2D(float2 p, float2 b) {
    float2 q = abs(p) - b;
    return length(max(q, 0.0f)) + min(max(q.x, q.y), 0.0f);
}

inline float2 rot2D(float2 p, float a) {
    float c = cos(a), s = sin(a);
    return float2(c * p.x - s * p.y, s * p.x + c * p.y);
}

struct SceneSample {
    float dist;
    float3 emission;
    bool isEmissive;
};

inline SceneSample sampleScene2D(float2 p, uint sceneMode) {
    if (sceneMode == 1u) {
        // White-furnace energy conservation test: empty interior, uniform 1.0 emissive outer wall
        float dOuter = max(max(-p.x, p.x - 256.0f), max(-p.y, p.y - 256.0f));
        // Distance to inside of [0, 256]^2 border (positive inside, <= 0 on/outside border)
        float dInside = -dOuter;
        return SceneSample{ dInside, float3(1.0f, 1.0f, 1.0f), true };
    }

    // 1. Emissive Lights (HDR)
    float dAmber   = sdBox2D(p - float2(48.0f, 128.0f), float2(4.5f, 40.0f)) - 1.5f;
    float dCyan    = length(p - float2(206.0f, 74.0f)) - 14.0f;
    float dMagenta = length(p - float2(198.0f, 198.0f)) - 10.0f;

    float dLight = dAmber;
    float3 emit = float3(3.8f, 1.5f, 0.35f);
    if (dCyan < dLight) {
        dLight = dCyan;
        emit = float3(0.30f, 2.40f, 3.60f);
    }
    if (dMagenta < dLight) {
        dLight = dMagenta;
        emit = float3(2.80f, 0.45f, 2.20f);
    }

    // 2. Opaque Occluders (including thin 4 px walls that stress-test bilinear light leaks!)
    // Thin vertical baffle wall directly right of amber bar (4.4 px thick)
    float dWall1 = sdBox2D(p - float2(86.0f, 128.0f), float2(2.2f, 54.0f));
    // Thin rotated diagonal slit blocker near cyan emitter (4.0 px thick)
    float dWall2 = sdBox2D(rot2D(p - float2(156.0f, 102.0f), 0.61f), float2(2.0f, 32.0f));
    // Solid circular pillar in lower-center
    float dPillar = length(p - float2(132.0f, 184.0f)) - 18.0f;
    // Thin horizontal upper baffle (5.0 px thick)
    float dWall3 = sdBox2D(p - float2(108.0f, 46.0f), float2(26.0f, 2.5f));

    float dOcc = min(min(dWall1, dWall2), min(dPillar, dWall3));

    if (dOcc <= dLight) {
        return SceneSample{ dOcc, float3(0.0f), false };
    }
    return SceneSample{ dLight, emit, true };
}

// Analytic sphere-trace along ray from `origin` in unit direction `dir` over distance [0, maxLen]
// Returns float4(radiance.rgb, transmittance): transmittance = 0 on hit, 1 on miss.
inline float4 traceSegment2D(float2 origin, float2 dir, float maxLen, uint sceneMode) {
    if (maxLen <= 1e-5f) {
        return float4(0.0f, 0.0f, 0.0f, 1.0f);
    }
    float t = 0.0f;
    const float eps = 0.08f;
    const int MAX_STEPS = 48;
    for (int i = 0; i < MAX_STEPS; i++) {
        float2 p = origin + dir * t;
        if (sceneMode == 0u && (p.x < 0.0f || p.x > 256.0f || p.y < 0.0f || p.y > 256.0f)) {
            return float4(0.0f, 0.0f, 0.0f, 1.0f);
        }
        SceneSample s = sampleScene2D(p, sceneMode);
        if (s.dist <= eps) {
            return float4(s.isEmissive ? s.emission : float3(0.0f), 0.0f);
        }
        t += s.dist;
        if (t >= maxLen) {
            break;
        }
    }
    // Check exact endpoint in white-furnace mode if ray exited box
    if (sceneMode == 1u) {
        float2 pe = origin + dir * maxLen;
        if (pe.x <= 0.05f || pe.x >= 255.95f || pe.y <= 0.05f || pe.y >= 255.95f) {
            return float4(1.0f, 1.0f, 1.0f, 0.0f);
        }
    }
    return float4(0.0f, 0.0f, 0.0f, 1.0f);
}

// ============================================================================
// CASCADE INTERVALS & ATLAS ADDRESSING (CONSTANT 512x512 ATLAS PER CASCADE)
// ============================================================================

inline float2 cascadeInterval(uint c, float baseInterval) {
    // Contiguous geometric intervals: [0, t0], [t0, 4*t0], [4*t0, 16*t0], [16*t0, 64*t0], [64*t0, 384]
    float tStart = (c == 0u) ? 0.0f : baseInterval * float(1u << (2u * (c - 1u)));
    float tEnd   = baseInterval * float(1u << (2u * c));
    if (c == 4u) {
        tEnd = max(tEnd, 384.0f); // Guarantee full diagonal coverage of 256x256 domain (diag = 362.04)
    }
    return float2(tStart, tEnd);
}

// Probe center in world pixel coordinates [0, 256]^2 for cascade c
inline float2 probeWorldPos(int2 probeIdx, uint c) {
    float spacing = float(1u << c);
    return (float2(probeIdx) + 0.5f) * spacing;
}

// Read ray (probeIdx, rayIdx) from cascade c's 512x512 atlas texture
inline float4 readCascadeTexel(texture2d<float, access::read> cascadeTex, int2 probeIdx, uint rayIdx, uint c, uint sceneW, uint sceneH) {
    int maxPx = int(sceneW >> c) - 1;
    int maxPy = int(sceneH >> c) - 1;
    int2 clamped = clamp(probeIdx, int2(0, 0), int2(maxPx, maxPy));
    uint angSide = 1u << (c + 1u); // 2, 4, 8, 16, 32
    uint ax = rayIdx & (angSide - 1u);
    uint ay = rayIdx >> (c + 1u);
    uint2 texCoord = uint2(uint(clamped.x) * angSide + ax, uint(clamped.y) * angSide + ay);
    return cascadeTex.read(texCoord);
}

// ============================================================================
// KERNEL 1: RADIANCE CASCADES TOP-DOWN TRACE & MERGE PASS (512x512 GRID)
// ============================================================================

kernel void rc_compute_and_merge_cascade(
    texture2d<float, access::read> upperCascade [[texture(0)]],
    texture2d<float, access::write> outCascade [[texture(1)]],
    constant RCUniforms &u [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint atlasW = u.width * 2u;  // 512
    uint atlasH = u.height * 2u; // 512
    if (gid.x >= atlasW || gid.y >= atlasH) return;

    uint c = u.cascadeIdx;
    uint angSide = 1u << (c + 1u);           // 2, 4, 8, 16, 32
    uint numRays = angSide * angSide;        // 4, 16, 64, 256, 1024
    int2 probeIdx = int2(gid.x >> (c + 1u), gid.y >> (c + 1u));
    uint ax = gid.x & (angSide - 1u);
    uint ay = gid.y & (angSide - 1u);
    uint rayIdx = ay * angSide + ax;

    float2 originP = probeWorldPos(probeIdx, c);
    float2 interval = cascadeInterval(c, u.baseInterval);
    float tStart = interval.x;
    float tEnd   = interval.y;

    // Top cascade: trace directly without upper merge
    if (c == u.numCascades - 1u) {
        float angle = (float(rayIdx) + 0.5f) * (TWO_PI / float(numRays));
        float2 dir = float2(cos(angle), sin(angle));
        float4 res = traceSegment2D(originP + dir * tStart, dir, tEnd - tStart, u.sceneMode);
        outCascade.write(res, gid);
        return;
    }

    // Bilinear parent probe mapping from cascade c -> cascade c + 1:
    // pos_{c+1}(u) == pos_c(ix) => u = (ix - 0.5) * 0.5
    float2 upperCoord = (float2(probeIdx) - 0.5f) * 0.5f;
    int2 upperBase = int2(floor(upperCoord));
    float2 f = clamp(upperCoord - float2(upperBase), 0.0f, 1.0f);
    float weights[4] = {
        (1.0f - f.x) * (1.0f - f.y),
        f.x * (1.0f - f.y),
        (1.0f - f.x) * f.y,
        f.x * f.y
    };
    int2 offsets[4] = { int2(0, 0), int2(1, 0), int2(0, 1), int2(1, 1) };

    uint upperNumRays = numRays * 4u;
    float upperTStart = cascadeInterval(c + 1u, u.baseInterval).x;

    if (u.useBilinearFix == 0u) {
        // STANDARD RADIANCE CASCADES: single near ray along coarse direction + bilinearly blended far cascade
        float angle = (float(rayIdx) + 0.5f) * (TWO_PI / float(numRays));
        float2 dir = float2(cos(angle), sin(angle));
        float4 nearInterval = traceSegment2D(originP + dir * tStart, dir, tEnd - tStart, u.sceneMode);

        float4 farMerged = float4(0.0f);
        for (int q = 0; q < 4; q++) {
            int2 upIdx = upperBase + offsets[q];
            float4 subAvg = float4(0.0f);
            for (uint k = 0u; k < 4u; k++) {
                subAvg += readCascadeTexel(upperCascade, upIdx, rayIdx * 4u + k, c + 1u, u.width, u.height);
            }
            farMerged += weights[q] * (subAvg * 0.25f);
        }
        float3 rad = nearInterval.rgb + nearInterval.a * farMerged.rgb;
        float trans = nearInterval.a * farMerged.a;
        outCascade.write(float4(rad, trans), gid);
    } else {
        // BILINEAR-FIX RADIANCE CASCADES (Sannikov / McGhee):
        // Cast near segment directly from child interval start to each parent probe's interval start!
        // Any thin occluder separating child probe from a parent probe across a wall immediately sets T=0
        // and prevents light leaking across walls.
        int maxUx = int(u.width >> (c + 1u)) - 1;
        int maxUy = int(u.height >> (c + 1u)) - 1;
        float4 accum = float4(0.0f);
        for (int q = 0; q < 4; q++) {
            float w = weights[q];
            if (w <= 0.0f) continue;
            int2 upIdx = clamp(upperBase + offsets[q], int2(0, 0), int2(maxUx, maxUy));
            float2 upPos = probeWorldPos(upIdx, c + 1u);

            float4 subAccum = float4(0.0f);
            for (uint k = 0u; k < 4u; k++) {
                uint subRay = rayIdx * 4u + k;
                float subAngle = (float(subRay) + 0.5f) * (TWO_PI / float(upperNumRays));
                float2 subDir = float2(cos(subAngle), sin(subAngle));

                float2 segStart = originP + subDir * tStart;
                float2 segEnd   = upPos   + subDir * upperTStart;
                float2 segVec   = segEnd - segStart;
                float segLen    = length(segVec);
                float2 segDir   = (segLen > 1e-5f) ? (segVec / segLen) : subDir;

                float4 nearSeg = traceSegment2D(segStart, segDir, segLen, u.sceneMode);
                float4 farVal  = readCascadeTexel(upperCascade, upIdx, subRay, c + 1u, u.width, u.height);
                subAccum += float4(nearSeg.rgb + nearSeg.a * farVal.rgb, nearSeg.a * farVal.a);
            }
            accum += w * (subAccum * 0.25f);
        }
        outCascade.write(accum, gid);
    }
}

// ============================================================================
// KERNEL 2: RESOLVE CASCADE 0 (4 RAYS/PIXEL) -> 256x256 RADIANCE FIELD
// ============================================================================

kernel void rc_resolve_output(
    texture2d<float, access::read> cascade0 [[texture(0)]],
    device float4 *outField [[buffer(0)]],
    constant RCUniforms &u [[buffer(1)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= u.width || gid.y >= u.height) return;
    float2 p = float2(gid) + 0.5f;
    // Inside solid emitters or occluders, output exact surface value for clean reference comparison
    if (u.sceneMode == 0u) {
        SceneSample s = sampleScene2D(p, u.sceneMode);
        if (s.dist <= 0.0f) {
            outField[gid.y * u.width + gid.x] = float4(s.isEmissive ? s.emission : float3(0.0f), 1.0f);
            return;
        }
    }
    uint bx = gid.x * 2u;
    uint by = gid.y * 2u;
    float3 sum = cascade0.read(uint2(bx,     by    )).rgb
               + cascade0.read(uint2(bx + 1, by    )).rgb
               + cascade0.read(uint2(bx,     by + 1)).rgb
               + cascade0.read(uint2(bx + 1, by + 1)).rgb;
    outField[gid.y * u.width + gid.x] = float4(sum * 0.25f, 1.0f);
}

// ============================================================================
// KERNEL 3: BRUTE-FORCE STRATIFIED MONTE CARLO GPU REFERENCE (1024 / 4096 SPP)
// ============================================================================

inline float hash12(float2 p) {
    float3 p3 = fract(float3(p.xyx) * 0.1031f);
    p3 += dot(p3, p3.yzx + 33.33f);
    return fract((p3.x + p3.y) * p3.z);
}

kernel void mc_reference_accumulate(
    device float4 *accumField [[buffer(0)]],
    constant RCUniforms &u [[buffer(1)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= u.width || gid.y >= u.height) return;
    uint idx = gid.y * u.width + gid.x;
    float2 p = float2(gid) + 0.5f;

    if (u.sceneMode == 0u) {
        SceneSample s = sampleScene2D(p, u.sceneMode);
        if (s.dist <= 0.0f) {
            if (u.batchOffset == 0u) {
                accumField[idx] = float4(s.isEmissive ? s.emission : float3(0.0f), 1.0f);
            }
            return;
        }
    }

    float jitter = hash12(float2(gid) + float(u.batchOffset) * 13.7f);
    float3 sum = float3(0.0f);
    float invTotal = 1.0f / float(u.spp);
    uint batchSize = min(256u, u.spp - u.batchOffset);
    for (uint i = 0u; i < batchSize; i++) {
        uint sIdx = u.batchOffset + i;
        float angle = (float(sIdx) + jitter) * (TWO_PI * invTotal);
        float2 dir = float2(cos(angle), sin(angle));
        float4 hit = traceSegment2D(p, dir, 384.0f, u.sceneMode);
        sum += hit.rgb;
    }

    float3 prev = (u.batchOffset == 0u) ? float3(0.0f) : accumField[idx].rgb;
    accumField[idx] = float4(prev + sum * invTotal, 1.0f);
}
