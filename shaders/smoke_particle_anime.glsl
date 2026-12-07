// Anime Hand-Drawn Dark Fantasy Smoke Particle — Complete Animation Cycle
// Designed for Texturang ShaderToy node (fast GPU rendering via ModernGL)
//
// Timeline (t in [0.0, 1.0]):
//   0.00 - 0.18 : Snappy anime puff ignition & rapid outward bloom
//   0.18 - 0.52 : Lush asymmetric billowing cloud puffs + detached floating micro-wisps
//   0.52 - 0.84 : Sweeping asymmetric anime cavity erosion into graceful crescent curls
//   0.84 - 1.00 : Thinning wispy curls & fading micro-puffs drifting upward, vanishing by 1.0
// For t > 1.0 (interactive timeline playback), loops seamlessly via fract(t).
//
// Optional Channels:
//   iChannel0 : Horizontal color ramp / palette LUT (u: 0=ink, 0.25=shadow, 0.58=mid, 0.90=highlight)
//   iChannel1 : Optional inner core accent color (e.g., forge ember or arcane glow during birth)

const float PI = 3.14159265359;

// --- Deterministic hashing & quintic smooth noise ---
float hash21(vec2 p) {
    p = fract(p * vec2(234.34, 435.345));
    p += dot(p, p + 34.23);
    return fract(p.x * p.y);
}

float vnoise(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    vec2 u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    float a = hash21(i);
    float b = hash21(i + vec2(1.0, 0.0));
    float c = hash21(i + vec2(0.0, 1.0));
    float d = hash21(i + vec2(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

float fbm3(vec2 p) {
    mat2 rot = mat2(0.80, -0.60, 0.60, 0.80);
    float v = 0.0;
    float a = 0.54;
    for (int i = 0; i < 3; i++) {
        v += a * vnoise(p);
        p = rot * p * 2.02 + vec2(13.7, -7.3);
        a *= 0.48;
    }
    return v;
}

float fbm2(vec2 p) {
    mat2 rot = mat2(0.80, -0.60, 0.60, 0.80);
    return 0.66 * vnoise(p) + 0.34 * vnoise(rot * p * 2.02 + vec2(5.1, 9.2));
}

mat2 rot2(float a) {
    float c = cos(a), s = sin(a);
    return mat2(c, -s, s, c);
}

float smin(float a, float b, float k) {
    float h = max(k - abs(a - b), 0.0) / max(k, 1e-5);
    return min(a, b) - h * h * k * 0.25;
}

float ssub(float a, float b, float k) {
    float h = max(k - abs(a + b), 0.0) / max(k, 1e-5);
    return max(a, -b) + h * h * k * 0.25;
}

float easeOutCubic(float x) {
    float u = 1.0 - clamp(x, 0.0, 1.0);
    return 1.0 - u * u * u;
}

float easeOutQuart(float x) {
    float u = 1.0 - clamp(x, 0.0, 1.0);
    return 1.0 - u * u * u * u;
}

float easeInQuad(float x) {
    float u = clamp(x, 0.0, 1.0);
    return u * u;
}

// Evaluates the billowing smoke particle field:
// returns vec4(sdf, sculpturalLight, innerHook, coreHeat)
vec4 evalSmokeField(vec2 p, float t) {
    // Snappy anime burst -> lingering billow -> gentle upward drift
    float expand = easeOutCubic(clamp(t * 1.28, 0.0, 1.0));
    float rise   = easeOutCubic(clamp(t * 0.90, 0.0, 1.0)) * 0.11 + t * 0.08;
    float birthS = mix(0.32, 1.0, easeOutQuart(clamp(t * 4.2, 0.0, 1.0)));
    float scale  = birthS * (1.0 - 0.06 * easeInQuad(clamp((t - 0.82) / 0.18, 0.0, 1.0)));

    vec2 q = p - vec2(0.0, -0.09 + rise);
    q = rot2(-0.12 * easeOutCubic(t)) * q;

    // Gentle fluid curl warp (smooth painterly curves)
    float warpAmt = mix(0.022, 0.072, expand);
    vec2 flowOff = vec2(-t * 0.28, -t * 1.05);
    vec2 warp = vec2(
        fbm2(q * 1.95 + flowOff + vec2(1.7, 4.3)) - 0.5,
        fbm2(q * 1.95 + flowOff + vec2(8.9, -2.1)) - 0.5
    );
    vec2 pw = q + warp * warpAmt;

    // Directional light for per-puff 3D dome shading (upper-left atmospheric light)
    vec3 lightDir = normalize(vec3(-0.56, 0.72, 0.41));

    // 10 asymmetric billowing cloud lobes + 3 truly detached asymmetric satellite micro-puffs
    // Format: vec4(dirX, dirY, baseRadius, travelDist)
    vec4 lobes[13];
    lobes[0]  = vec4(-0.06,  0.06, 0.255, 0.05); // warm core puff
    lobes[1]  = vec4(-0.56,  0.72, 0.265, 0.36); // dominant upper-left crown billow
    lobes[2]  = vec4( 0.68,  0.46, 0.230, 0.39); // upper-right sweeping billow
    lobes[3]  = vec4(-0.96,  0.04, 0.215, 0.43); // far-left rolling puff
    lobes[4]  = vec4( 0.92, -0.26, 0.200, 0.42); // right cheek billow
    lobes[5]  = vec4( 0.12,  0.98, 0.210, 0.44); // tall top billowing crest
    lobes[6]  = vec4(-0.60, -0.74, 0.195, 0.35); // lower-left belly puff
    lobes[7]  = vec4( 0.38, -0.86, 0.180, 0.35); // lower-right anchor puff
    lobes[8]  = vec4(-0.18, -0.92, 0.155, 0.33); // bottom-center tuck puff
    lobes[9]  = vec4( 0.80,  0.14, 0.165, 0.46); // right-mid accent billow
    // Truly detached asymmetric floating micro-puffs (widely staggered, no symmetry!)
    lobes[10] = vec4( 0.84,  0.76, 0.088, 0.74); // far upper-right detached wisp
    lobes[11] = vec4(-0.92, -0.52, 0.078, 0.72); // far lower-left trailing wisp
    lobes[12] = vec4(-0.34,  0.96, 0.068, 0.76); // high rising top-left spark puff

    float swirls[13];
    swirls[0]  =  0.15;
    swirls[1]  =  0.60;
    swirls[2]  = -0.75;
    swirls[3]  =  0.90;
    swirls[4]  = -0.95;
    swirls[5]  = -0.25;
    swirls[6]  =  0.75;
    swirls[7]  = -0.70;
    swirls[8]  =  0.35;
    swirls[9]  = -0.85;
    swirls[10] = -1.10;
    swirls[11] =  1.05;
    swirls[12] =  0.70;

    float dMain = 1e5;
    float dSat  = 1e5;

    // Sharp-enough per-puff dominance produces sculpted scalloped anime cloud cel-bands!
    float litWeightSum = 0.0;
    float litSum       = 0.0;
    float frontHook    = 0.0;

    float kMerge = mix(0.042, 0.062, expand) * scale;

    for (int i = 0; i < 13; i++) {
        bool isSat = (i >= 10);
        vec2 dir = normalize(lobes[i].xy + vec2(1e-4, 0.0));
        float baseR = lobes[i].z;
        float travel = lobes[i].w;
        float swirl = swirls[i];

        float curlAngle = swirl * 0.22 * easeOutCubic(t);
        vec2 cDir = rot2(curlAngle) * dir;

        float moveProg = isSat ? easeOutCubic(clamp((t - 0.08) * 1.12, 0.0, 1.0)) : expand;
        vec2 center = cDir * (travel * moveProg * scale);
        center.y += 0.045 * t * (0.35 + 0.65 * dir.y);

        float rGrow = mix(0.76, 1.08, easeOutCubic(clamp(t * 1.45, 0.0, 1.0)));
        float rTail = isSat
            ? (smoothstep(0.08, 0.24, t) * (1.0 - 0.55 * smoothstep(0.80, 0.99, t)))
            : (1.0 - 0.16 * smoothstep(0.78 + 0.012 * float(i), 0.99, t));
        float rad = baseR * scale * rGrow * rTail;

        vec2 lp = pw - center;
        float dist = length(lp);

        float ang = atan(lp.y, lp.x);
        float wobble = 0.010 * sin(ang * 2.0 + float(i) * 2.1 + t * 1.4)
                     + 0.005 * cos(ang * 3.0 - float(i) * 1.7 + t * 1.1);
        float effRad = max(rad + wobble * scale, 0.0005);
        float dLobe = dist - effRad;

        // Per-puff 3D dome lighting -> scalloped billowing cel-shadow arcs!
        vec2 nXY = lp / max(effRad * 1.05, 0.01);
        float r2 = dot(nXY, nXY);
        float nZ = sqrt(max(1.0 - min(r2, 0.96), 0.04));
        vec3 lobeN = normalize(vec3(nXY * 0.92, nZ));
        float lobeNdl = dot(lobeN, lightDir) * 0.5 + 0.5;

        // Subtle lobe depth hierarchy (upper-left lobes slightly brighter, bottom belly deeper shadow)
        float depthBias = (0.10 * dir.y - 0.06 * dir.x) + (isSat ? 0.08 : 0.0);
        // Inner puff dome lift so center of foreground billows glows softly
        float puffCrown = smoothstep(1.0, 0.15, r2) * 0.10;
        float lobeLit = clamp(lobeNdl * 0.88 + puffCrown + depthBias, 0.0, 1.0);

        // Smooth softmax weighting so each billow keeps its curved highlight cap without pinch artifacts
        float w = exp(-max(dLobe, -effRad * 0.40) * 16.0) * (1.0 - smoothstep(0.01, 0.14, dLobe));
        float frontBoost = (i == 1 || i == 2 || i == 5) ? 1.50 : (i == 0 ? 1.30 : 1.0);
        litSum       += lobeLit * w * frontBoost;
        litWeightSum += w * frontBoost;

        // ONE restrained, soft curved anime overlap hook on the dominant upper-left billow (i==1)
        if (i == 1) {
            vec2 rimDir = lp / max(dist, 1e-4);
            float shadowArc = smoothstep(0.48, 0.88, dot(rimDir, normalize(vec2(0.50, -0.86))));
            float arcLine = 1.0 - smoothstep(0.0, 0.012, abs(dLobe));
            frontHook = arcLine * shadowArc * (1.0 - smoothstep(0.42, 0.64, t));
        }

        if (isSat) {
            dSat = min(dSat, dLobe);
        } else {
            dMain = smin(dMain, dLobe, kMerge);
        }
    }

    // Tight smooth-min lets satellite micro-puffs pinch off organically, then float cleanly free
    float dUnion = smin(dMain, dSat, 0.014 * scale);

    // Subtle organic brush wobble on the outer silhouette
    float edgeNoise = (fbm2(pw * 3.4 + vec2(-0.5, -t * 1.1)) - 0.5);
    float dSmoke = dUnion + edgeNoise * mix(0.018, 0.034, t) * scale;

    // --- Sweeping Asymmetric Anime Cavity Erosion (t = 0.46 -> 0.995) ---
    // Calibrated so graceful crescent wisps remain expressive through t = 0.95,
    // then cleanly evaporate to zero by t = 0.998!
    float dEroded = dSmoke;
    float erodeGlobal = smoothstep(0.44, 0.995, t);

    if (erodeGlobal > 0.001) {
        // 5 staggered asymmetric sweeping cavities: vec4(x, y, maxRad, startT)
        vec4 holes[5];
        holes[0] = vec4(-0.14, -0.14, 0.265, 0.46); // main sweeping lower-left core hollow
        holes[1] = vec4( 0.28, -0.04, 0.225, 0.55); // right-mid crescent bite
        holes[2] = vec4(-0.22,  0.26, 0.210, 0.64); // upper-left wispy split
        holes[3] = vec4( 0.06, -0.40, 0.215, 0.60); // bottom breakaway carve
        holes[4] = vec4( 0.22,  0.34, 0.205, 0.71); // top-right late crescent carve

        for (int j = 0; j < 5; j++) {
            float hp = smoothstep(holes[j].w, 0.995, t);
            hp = easeOutCubic(hp);
            if (hp <= 0.001) continue;

            vec2 hPos = holes[j].xy * mix(0.84, 1.14, t) + vec2(0.03 * sin(float(j) * 2.1 + t * 2.0), t * 0.07);
            vec2 hpVec = pw - hPos;
            hpVec = rot2(0.52 * float(j) - 0.22) * hpVec;
            hpVec.x *= 0.85;
            hpVec.y *= 1.16;

            float hNoise = (fbm2(pw * 4.0 + float(j) * 4.7 - vec2(0.0, t * 1.35)) - 0.5) * 0.040;
            float hRad = holes[j].z * hp;
            float dHole = length(hpVec) - max(hRad + hNoise, 0.0);
            dEroded = ssub(dEroded, dHole, 0.068);
        }

        // Gentle late-stage wisp thinning across [0.78 -> 0.998]
        float fineErode = fbm3(pw * 4.0 + vec2(2.4, -t * 1.5));
        float thinOut = easeInQuad(clamp((t - 0.78) / 0.22, 0.0, 1.0)) * (0.085 + 0.060 * fineErode);
        dEroded += thinOut;
    }

    // Smooth final evaporation right at the very end [0.965 -> 1.00]
    float finalVanish = smoothstep(0.965, 1.00, t);
    dEroded += finalVanish * 0.24;

    // Frame safety margin so wisps never clip the square texture border
    float borderDist = max(abs(p.x), abs(p.y));
    dEroded += smoothstep(0.87, 0.985, borderDist) * 0.26;

    // Sculptural scalloped per-puff lighting (88% per-lobe 3D dome, 12% subtle global fill)
    float puffLight = (litWeightSum > 1e-4) ? (litSum / litWeightSum) : 0.5;
    puffLight = clamp(puffLight * 0.88 + (0.5 + p.y * 0.14 - p.x * 0.10) * 0.12, 0.0, 1.0);

    // Mask internal hook cleanly inside the solid interior
    frontHook *= smoothstep(-0.030, -0.080, dEroded);

    // Core heat/glow factor for ember & arcane variants (bright at ignition, cools smoothly)
    float coreHeat = smoothstep(0.42, 0.04, length(q)) * (1.0 - smoothstep(0.06, 0.42, t));

    return vec4(dEroded, puffLight, frontHook, coreHeat);
}

vec3 sampleSmokeTone(float u, bool hasPalette) {
    u = clamp(u, 0.02, 0.98);
    if (hasPalette) {
        return texture(iChannel0, vec2(u, 0.5)).rgb;
    }
    vec3 cInk  = vec3(0.09, 0.08, 0.13);
    vec3 cDark = vec3(0.19, 0.17, 0.24);
    vec3 cMid  = vec3(0.47, 0.43, 0.47);
    vec3 cHigh = vec3(0.83, 0.79, 0.76);
    if (u < 0.28) return mix(cInk, cDark, u / 0.28);
    if (u < 0.65) return mix(cDark, cMid, (u - 0.28) / 0.37);
    return mix(cMid, cHigh, (u - 0.65) / 0.35);
}

vec4 renderSmokeParticle(vec2 uv, float t, bool hasPalette, bool hasAccent) {
    vec2 p = uv * 2.0 - 1.0;

    vec4 field = evalSmokeField(p, t);
    float d = field.x;
    float puffLight = field.y;
    float frontHook = field.z;
    float coreHeat = field.w;

    float px = 2.0 / max(min(iResolution.x, iResolution.y), 64.0);

    // Subtle organic brush contour micro-variation
    float inkWobble = (vnoise(p * 16.0 + vec2(t * 1.2, -t * 1.0)) - 0.5) * px * 1.1;
    float dEdge = d + inkWobble;

    // Clean outside cutoff -> exact black (0,0,0,0) for Texturang Output alpha key
    if (dEdge > px * 1.2) {
        return vec4(0.0, 0.0, 0.0, 0.0);
    }

    // Outer SDF gradient for directional variable-weight ink & rim light
    float eps = max(px * 2.5, 0.010);
    float dX = evalSmokeField(p + vec2(eps, 0.0), t).x;
    float dY = evalSmokeField(p + vec2(0.0, eps), t).x;
    vec2 gradSDF = normalize(vec2(dX - d, dY - d) + vec2(1e-5));

    vec2 light2D = normalize(vec2(-0.56, 0.72));
    float edgeLight = clamp(dot(gradSDF, light2D) * 0.5 + 0.5, 0.0, 1.0);

    // Restrained painterly brush variation (clean sculptural bands, zero noisy blotchiness)
    float gentleCloud = (fbm2(p * 2.8 + vec2(0.4, -t * 1.0)) - 0.5) * 0.085;
    float paperGrain  = (vnoise(p * 36.0) - 0.5) * 0.022;

    // Combine scalloped per-puff 3D dome light + outer rim catchlight
    float edgeBoost = (1.0 - smoothstep(-0.01, -0.095, d)) * (edgeLight - 0.44) * 0.30;
    float lit = clamp(puffLight + edgeBoost + gentleCloud + paperGrain, 0.0, 1.0);
    lit -= frontHook * 0.10;

    // --- Refined Anime Painterly Cel-Shading (crisp-soft sculpted bands + backlit rim) ---
    float bShadowMid = smoothstep(0.40, 0.432, lit);
    float bMidHigh   = smoothstep(0.645, 0.678, lit);
    float rimGlow    = smoothstep(0.75, 0.90, edgeLight) * (1.0 - smoothstep(-0.006, -0.055, d));

    float tonePos = 0.16 + bShadowMid * 0.38 + bMidHigh * 0.33 + rimGlow * 0.11;

    // Dissolving wisps lighten gently & feel airier near end of life
    float lateFade = smoothstep(0.76, 0.98, t);
    tonePos = mix(tonePos, 0.52, lateFade * 0.22);

    vec3 smokeCol = sampleSmokeTone(tonePos, hasPalette);
    vec3 inkCol   = sampleSmokeTone(0.04, hasPalette) * 0.60;
    inkCol = max(inkCol, vec3(0.055, 0.050, 0.068));

    // Optional cel-stylized birth core glow (Ember / Arcane variants via iChannel1)
    if (hasAccent && coreHeat > 0.001) {
        vec3 accent = texture(iChannel1, vec2(0.5, 0.5)).rgb;
        float glowField = coreHeat + gentleCloud * 1.4 + (0.5 - lit) * 0.20;
        float glowBand1 = smoothstep(0.24, 0.35, glowField);
        float glowBand2 = smoothstep(0.50, 0.62, glowField);
        float heatMix = glowBand1 * 0.42 + glowBand2 * 0.42;
        smokeCol = mix(smokeCol, accent, heatMix);
    }

    // Subtle dark-fantasy shadow wash along bottom-right edges
    float underWash = smoothstep(-0.08, -0.005, d) * (1.0 - edgeLight) * 0.18;
    smokeCol = mix(smokeCol, inkCol, underWash);

    // --- Delicate Variable-Weight Hand-Inked Contours (Not Overdone) ---
    float lineW = mix(2.15, 0.95, edgeLight) * px * mix(1.0, 0.68, lateFade);
    float outerInk = smoothstep(-lineW - px * 0.85, -lineW * 0.20, dEdge);
    float outerInkStrength = mix(0.84, 0.36, edgeLight) * mix(1.0, 0.54, lateFade);

    // Single delicate foreground puff crease accent
    float innerInk = frontHook * 0.38;

    float totalInk = clamp(max(outerInk * outerInkStrength, innerInk), 0.0, 0.88);
    vec3 finalCol = mix(smokeCol, inkCol, totalInk);

    // Clean silhouette cutoff for Texturang Output chroma-key alpha
    float alpha = 1.0 - smoothstep(-px * 0.85, px * 0.85, dEdge);
    if (alpha < 0.35) {
        return vec4(0.0, 0.0, 0.0, 0.0);
    }

    // Guarantee opaque pixels stay safely above black chroma-key threshold
    finalCol = max(finalCol, vec3(0.048, 0.045, 0.058));
    return vec4(finalCol, alpha);
}

void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    vec2 uv = fragCoord / max(iResolution.xy, vec2(1.0));

    // Exact [0, 1] lifecycle for export; seamless looping for continuous live playback > 1.0s
    float t = (iTime <= 1.0) ? clamp(iTime, 0.0, 1.0) : fract(iTime);

    bool hasPalette = (textureSize(iChannel0, 0).x > 2);
    bool hasAccent  = (textureSize(iChannel1, 0).x > 2);

    fragColor = renderSmokeParticle(uv, t, hasPalette, hasAccent);
}
