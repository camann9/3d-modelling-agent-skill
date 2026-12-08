import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';

let scene, camera, renderer, controls;
let currentMeshGroup = null;
const loader = new GLTFLoader();
const raycaster = new THREE.Raycaster();
const mouse = new THREE.Vector2();

let selectedMeshes = []; // Ordered list of currently selected meshes (Shift+Click multi-select)
let openComments = [];
let editingCommentId = null;
let pendingRegionDraft = null; // Active Ctrl+Drag region snapshot & metadata before save
let viewerConfig = {};
let initialCameraApplied = false;
let modelBounds = null;

// --- Walking Mode State ---
let isWalkMode = false;
let isPointerLocked = false;
let isWalkDragging = false;
let walkFloorY = 0.0;
let walkEyeHeight = 64.0;      // inches above floor (34" .. 84")
let walkTargetEyeHeight = 64.0;
let walkYaw = 0.0;             // radians (0 = looking along -Z)
let walkPitch = 0.0;           // radians
let walkFov = 62.0;
let walkTargetFov = 62.0;
const WALK_BASE_FOV = 62.0;
const WALK_RADIUS = 11.5;      // horizontal collision capsule radius (inches)
const WALK_SPEED = 56.0;       // inches / sec (~3.2 mph comfortable indoor walk)
const WALK_SPRINT_MULT = 1.75;
const keysPressed = new Set();
let collidableMeshes = [];
const walkRaycaster = new THREE.Raycaster();
const clock = new THREE.Clock();

// --- Lighting Rig State ---
let lightingMode = 'natural'; // 'natural' | 'lamps' | 'bright'
const LIGHTING_CYCLE = ['natural', 'lamps', 'bright'];
let lightRig = {
  ambient: null,
  hemi: null,
  exteriorSun: null,
  baySun: null,
  baySkyFill: null,
  diningArchway: null,
  roomBounce: null,
  customSpotLights: [],
  customPointLights: [],
  lampLights: [],
  lampGlowMeshes: [],
};

const container = document.getElementById('canvas-container');
const loadingOverlay = document.getElementById('loading-overlay');
const loadingText = document.getElementById('loading-text');
const regionSelectBox = document.getElementById('region-select-box');
const walkCrosshair = document.getElementById('walk-crosshair');
const walkBanner = document.getElementById('walk-banner');
const walkHud = document.getElementById('walk-hud');
const walkHudHeight = document.getElementById('walk-hud-height');
const walkHudZoom = document.getElementById('walk-hud-zoom');
const walkHudLock = document.getElementById('walk-hud-lock');

// Layer visibility state
const layerStates = {};
const STATE_CYCLE = ['opaque', 'xray', 'hidden'];

function getMeshDisplayName(mesh) {
  const data = mesh.userData || {};
  const extras = data.extras || {};
  return extras.name || mesh.name || 'Component';
}

function getMeshScope(mesh) {
  const data = mesh.userData || {};
  const extras = data.extras || {};
  return extras.scope || data.scope || 'in-scope';
}

function escapeHtml(str) {
  return String(str)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

function getNextState(currentState) {
  const idx = STATE_CYCLE.indexOf(currentState);
  return STATE_CYCLE[(idx + 1) % STATE_CYCLE.length];
}

function updateStateButton(btn, state) {
  btn.className = `vis-cycle-btn state-${state}`;
  if (state === 'opaque') btn.innerHTML = '👁️ Opaque';
  else if (state === 'xray') btn.innerHTML = '🌫️ X-Ray';
  else btn.innerHTML = '🚫 Hidden';
}

function updateCompStateButton(btn, state) {
  btn.className = `vis-cycle-btn state-${state}`;
  if (state === 'opaque') btn.innerHTML = '👁️ Opaque (Clickable)';
  else if (state === 'xray') btn.innerHTML = '🌫️ X-Ray (Pass-thru)';
  else btn.innerHTML = '🚫 Hidden';
}

function setMaterialState(mat, state) {
  if (state === 'xray') {
    mat.transparent = true;
    mat.opacity = 0.25;
    mat.depthWrite = false;
  } else {
    mat.transparent = false;
    mat.opacity = 1.0;
    mat.depthWrite = true;
  }
  mat.needsUpdate = true;
}

function applyMeshState(mesh, state) {
  mesh.userData.effectiveState = state;
  if (state === 'hidden') {
    mesh.visible = false;
    mesh.userData.isClickable = false;
  } else if (state === 'xray') {
    mesh.visible = true;
    mesh.userData.isClickable = false;
    const mats = Array.isArray(mesh.userData.baseMaterial)
      ? mesh.userData.baseMaterial
      : [mesh.userData.baseMaterial];
    mats.forEach(m => setMaterialState(m, 'xray'));
  } else {
    mesh.visible = true;
    mesh.userData.isClickable = true;
    const mats = Array.isArray(mesh.userData.baseMaterial)
      ? mesh.userData.baseMaterial
      : [mesh.userData.baseMaterial];
    mats.forEach(m => setMaterialState(m, 'opaque'));
  }
  rebuildCollidableMeshes();
}

// --- Pleasant, Subtle Selection Highlight (preserves wood texture + DoubleSide + crisp cyan edges!) ---
function _applySelectedHighlight(mesh) {
  if (!mesh || !mesh.userData.baseMaterial) return;
  _restoreMeshVisual(mesh);

  const makeSubtleMat = (orig) => {
    const m = orig.clone();
    m.side = THREE.DoubleSide;
    if ('emissive' in m && m.emissive) {
      m.emissive = new THREE.Color(0x38bdf8);
      m.emissiveIntensity = 0.24;
    } else if ('color' in m && m.color) {
      m.color = m.color.clone().lerp(new THREE.Color(0x7dd3fc), 0.28);
    }
    m.needsUpdate = true;
    return m;
  };

  if (Array.isArray(mesh.userData.baseMaterial)) {
    const hlMats = mesh.userData.baseMaterial.map(makeSubtleMat);
    mesh.userData.highlightMat = hlMats;
    mesh.material = hlMats;
  } else {
    const hlMat = makeSubtleMat(mesh.userData.baseMaterial);
    mesh.userData.highlightMat = hlMat;
    mesh.material = hlMat;
  }

  // Crisp subtle wireframe edge outline around selected component
  try {
    const edgesGeom = new THREE.EdgesGeometry(mesh.geometry, 25);
    const edgesMat = new THREE.LineBasicMaterial({
      color: 0x38bdf8,
      transparent: true,
      opacity: 0.9,
      depthTest: true,
    });
    const edgeLines = new THREE.LineSegments(edgesGeom, edgesMat);
    edgeLines.renderOrder = 10;
    edgeLines.userData.isHelperOutline = true;
    mesh.add(edgeLines);
    mesh.userData.selectionOutline = edgeLines;
  } catch (e) {
    // Ignore outline failure on degenerate geometries
  }
}

function _restoreMeshVisual(mesh) {
  if (!mesh) return;
  if (mesh.userData.selectionOutline) {
    const line = mesh.userData.selectionOutline;
    mesh.remove(line);
    if (line.geometry) line.geometry.dispose();
    if (line.material) line.material.dispose();
    mesh.userData.selectionOutline = null;
  }
  if (mesh.userData.highlightMat) {
    if (Array.isArray(mesh.userData.highlightMat)) {
      mesh.userData.highlightMat.forEach(m => m.dispose());
    } else {
      mesh.userData.highlightMat.dispose();
    }
    mesh.userData.highlightMat = null;
  }
  if (mesh.userData.baseMaterial) {
    mesh.material = mesh.userData.baseMaterial;
    if (mesh.userData.effectiveState) {
      applyMeshState(mesh, mesh.userData.effectiveState);
    }
  }
}

function getCameraSnapshotData() {
  const rect = renderer.domElement.getBoundingClientRect();
  let tx = controls.target.x;
  let ty = controls.target.y;
  let tz = controls.target.z;
  if (isWalkMode) {
    const dir = new THREE.Vector3();
    camera.getWorldDirection(dir);
    tx = camera.position.x + dir.x * 80.0;
    ty = camera.position.y + dir.y * 80.0;
    tz = camera.position.z + dir.z * 80.0;
  }
  return {
    position: [
      Number(camera.position.x.toFixed(2)),
      Number(camera.position.y.toFixed(2)),
      Number(camera.position.z.toFixed(2)),
    ],
    target: [
      Number(tx.toFixed(2)),
      Number(ty.toFixed(2)),
      Number(tz.toFixed(2)),
    ],
    fov: Number(camera.fov.toFixed(2)),
    viewport: [Math.round(rect.width), Math.round(rect.height)],
  };
}

function restoreCameraPose(camData) {
  if (!camData || !camData.position || !camData.target) return;
  if (isWalkMode) {
    camera.position.set(camData.position[0], camData.position[1], camData.position[2]);
    const dx = camData.target[0] - camData.position[0];
    const dy = camData.target[1] - camData.position[1];
    const dz = camData.target[2] - camData.position[2];
    const horiz = Math.hypot(dx, dz) || 1e-4;
    walkYaw = Math.atan2(-dx, -dz);
    walkPitch = Math.max(-1.42, Math.min(1.42, Math.atan2(dy, horiz)));
    walkEyeHeight = Math.max(30, Math.min(90, camData.position[1] - walkFloorY));
    walkTargetEyeHeight = walkEyeHeight;
    if (camData.fov) {
      walkFov = camData.fov;
      walkTargetFov = camData.fov;
      camera.fov = walkFov;
      camera.updateProjectionMatrix();
    }
    applyWalkCameraOrientation();
    updateWalkHUD();
    return;
  }
  camera.position.set(camData.position[0], camData.position[1], camData.position[2]);
  controls.target.set(camData.target[0], camData.target[1], camData.target[2]);
  if (camData.fov) {
    camera.fov = camData.fov;
    camera.updateProjectionMatrix();
  }
  controls.update();
}

// --- Configurable Architectural Lighting Rig (Daylight / Evening Lamps / Bright Flat) ---
function setupLightingRig() {
  const lcfg = viewerConfig.lighting || null;

  // Base Ambient & Hemisphere
  lightRig.ambient = new THREE.AmbientLight(0xffffff, lcfg ? (lcfg.ambient_intensity ?? 0.34) : 0.65);
  scene.add(lightRig.ambient);

  lightRig.hemi = new THREE.HemisphereLight(
    lcfg && lcfg.hemi_sky ? new THREE.Color(lcfg.hemi_sky) : 0xffffff,
    lcfg && lcfg.hemi_ground ? new THREE.Color(lcfg.hemi_ground) : 0x444455,
    lcfg ? (lcfg.hemi_intensity ?? 0.52) : 0.40
  );
  lightRig.hemi.position.set(0, 1000, 0);
  scene.add(lightRig.hemi);

  // Classic Exterior Sun (used for exterior projects or softly blended outside)
  lightRig.exteriorSun = new THREE.DirectionalLight(0xffffff, lcfg ? (lcfg.exterior_sun_intensity ?? 0.55) : 1.25);
  lightRig.exteriorSun.position.set(600, 900, 700);
  lightRig.exteriorSun.castShadow = !lcfg; // Disable roof-blocking exterior shadows when interior window lights are active!
  lightRig.exteriorSun.shadow.mapSize.width = 2048;
  lightRig.exteriorSun.shadow.mapSize.height = 2048;
  lightRig.exteriorSun.shadow.camera.near = 10;
  lightRig.exteriorSun.shadow.camera.far = 3000;
  const d = 700;
  lightRig.exteriorSun.shadow.camera.left = -d;
  lightRig.exteriorSun.shadow.camera.right = d;
  lightRig.exteriorSun.shadow.camera.top = d;
  lightRig.exteriorSun.shadow.camera.bottom = -d;
  lightRig.exteriorSun.shadow.bias = -0.0005;
  scene.add(lightRig.exteriorSun);

  if (lcfg) {
    renderer.toneMappingExposure = lcfg.exposure ?? 1.18;

    // 1. Optional Named Interior Spot / Fill Lights (backward-compatible aliases for spot_lights[])
    if (lcfg.bay_sun) {
      const b = lcfg.bay_sun;
      const spot = new THREE.SpotLight(new THREE.Color(b.color || '#fff8ea'), b.intensity ?? 4.2, b.distance ?? 460, b.angle ?? 1.18, b.penumbra ?? 0.65, b.decay ?? 0.35);
      spot.position.set(b.pos[0], b.pos[1], b.pos[2]);
      spot.target.position.set(b.target[0], b.target[1], b.target[2]);
      spot.castShadow = b.cast_shadow !== false;
      spot.shadow.mapSize.width = 2048;
      spot.shadow.mapSize.height = 2048;
      spot.shadow.camera.near = 12;
      spot.shadow.camera.far = 420;
      spot.shadow.bias = -0.0004;
      spot.shadow.normalBias = 0.18;
      scene.add(spot);
      scene.add(spot.target);
      lightRig.baySun = spot;
    }

    if (lcfg.bay_sky_fill) {
      const f = lcfg.bay_sky_fill;
      const fill = new THREE.SpotLight(new THREE.Color(f.color || '#e6f2ff'), f.intensity ?? 2.4, f.distance ?? 340, f.angle ?? 1.32, f.penumbra ?? 0.92, f.decay ?? 0.45);
      fill.position.set(f.pos[0], f.pos[1], f.pos[2]);
      fill.target.position.set(f.target[0], f.target[1], f.target[2]);
      fill.castShadow = false;
      scene.add(fill);
      scene.add(fill.target);
      lightRig.baySkyFill = fill;
    }

    if (lcfg.dining_archway) {
      const a = lcfg.dining_archway;
      const arch = new THREE.SpotLight(new THREE.Color(a.color || '#ffe0b5'), a.intensity ?? 3.0, a.distance ?? 340, a.angle ?? 1.08, a.penumbra ?? 0.78, a.decay ?? 0.45);
      arch.position.set(a.pos[0], a.pos[1], a.pos[2]);
      arch.target.position.set(a.target[0], a.target[1], a.target[2]);
      arch.castShadow = a.cast_shadow !== false;
      arch.shadow.mapSize.width = 1024;
      arch.shadow.mapSize.height = 1024;
      arch.shadow.camera.near = 12;
      arch.shadow.camera.far = 320;
      arch.shadow.bias = -0.0005;
      arch.shadow.normalBias = 0.2;
      scene.add(arch);
      scene.add(arch.target);
      lightRig.diningArchway = arch;
    }

    if (lcfg.room_bounce) {
      const rb = lcfg.room_bounce;
      const pt = new THREE.PointLight(new THREE.Color(rb.color || '#fff7ec'), rb.intensity ?? 1.05, rb.distance ?? 280, rb.decay ?? 0.85);
      pt.position.set(rb.pos[0], rb.pos[1], rb.pos[2]);
      pt.castShadow = false;
      scene.add(pt);
      lightRig.roomBounce = pt;
    }

    // 4b. Generic Configurable Interior Spot & Point Lights (preferred schema for new projects)
    if (Array.isArray(lcfg.spot_lights)) {
      lcfg.spot_lights.forEach((s) => {
        const spot = new THREE.SpotLight(
          new THREE.Color(s.color || '#fff8ea'),
          s.intensity ?? 2.8,
          s.distance ?? 420,
          s.angle ?? 1.2,
          s.penumbra ?? 0.8,
          s.decay ?? 0.4
        );
        spot.position.set(s.pos[0], s.pos[1], s.pos[2]);
        spot.target.position.set(s.target[0], s.target[1], s.target[2]);
        spot.castShadow = s.cast_shadow === true;
        if (spot.castShadow) {
          spot.shadow.mapSize.width = 1024;
          spot.shadow.mapSize.height = 1024;
          spot.shadow.camera.near = 12;
          spot.shadow.camera.far = s.distance ?? 420;
          spot.shadow.bias = -0.0005;
          spot.shadow.normalBias = 0.2;
        }
        spot.userData.naturalIntensity = s.intensity ?? 2.8;
        spot.userData.wantsShadow = s.cast_shadow === true;
        scene.add(spot);
        scene.add(spot.target);
        lightRig.customSpotLights.push(spot);
      });
    }
    if (Array.isArray(lcfg.point_lights)) {
      lcfg.point_lights.forEach((p) => {
        const pt = new THREE.PointLight(
          new THREE.Color(p.color || '#fff7ec'),
          p.intensity ?? 1.5,
          p.distance ?? 320,
          p.decay ?? 0.5
        );
        pt.position.set(p.pos[0], p.pos[1], p.pos[2]);
        pt.castShadow = false;
        pt.userData.naturalIntensity = p.intensity ?? 1.5;
        scene.add(pt);
        lightRig.customPointLights.push(pt);
      });
    }

    // 5. Evening Lamps Rig (PointLights & Downward Reading SpotLights configured via lamps_mode.sources)
    if (lcfg.lamps_mode && Array.isArray(lcfg.lamps_mode.sources)) {
      lcfg.lamps_mode.sources.forEach((src) => {
        const col = new THREE.Color(src.color || '#fff5e6');
        let lightObj;
        if (src.type === 'spot' && Array.isArray(src.target)) {
          const sp = new THREE.SpotLight(col, 0.0, src.distance ?? 240, src.angle ?? 1.15, src.penumbra ?? 0.85, src.decay ?? 0.65);
          sp.position.set(src.pos[0], src.pos[1], src.pos[2]);
          sp.target.position.set(src.target[0], src.target[1], src.target[2]);
          if (src.cast_shadow) {
            sp.castShadow = true;
            sp.shadow.mapSize.width = 512;
            sp.shadow.mapSize.height = 512;
            sp.shadow.camera.near = 4.0;
            sp.shadow.camera.far = src.distance ?? 240;
            sp.shadow.bias = -0.0015;
            sp.shadow.normalBias = 0.2;
          }
          scene.add(sp);
          scene.add(sp.target);
          lightObj = sp;
        } else {
          const pl = new THREE.PointLight(col, 0.0, src.distance ?? 250, src.decay ?? 0.68);
          pl.position.set(src.pos[0], src.pos[1], src.pos[2]);
          if (src.cast_shadow) {
            pl.castShadow = true;
            pl.shadow.mapSize.width = 512;
            pl.shadow.mapSize.height = 512;
            pl.shadow.camera.near = 5.0;
            pl.shadow.camera.far = src.distance ?? 260;
            pl.shadow.bias = -0.002;
            pl.shadow.normalBias = 0.25;
          }
          scene.add(pl);
          lightObj = pl;
        }
        lightObj.userData.targetIntensity = src.intensity ?? 2.8;
        lightObj.userData.wantsShadow = src.cast_shadow === true;
        lightRig.lampLights.push(lightObj);
      });
    }
  }

  applyLightingMode(lightingMode);
}

function setLampEmissiveGlow(enabled) {
  if (!currentMeshGroup) return;
  const shadeMap = viewerConfig?.lighting?.lamps_mode?.lamp_shade_meshes || {};
  const keys = Object.keys(shadeMap);
  if (keys.length === 0) return;

  currentMeshGroup.traverse((child) => {
    if (!child.isMesh || child.userData.isHelperOutline) return;
    const nm = getMeshDisplayName(child).toLowerCase();
    const spec = shadeMap[nm];
    if (!spec) return;
    const mats = Array.isArray(child.userData.baseMaterial)
      ? child.userData.baseMaterial
      : (child.userData.baseMaterial ? [child.userData.baseMaterial] : []);
    mats.forEach((m) => {
      if (!('emissive' in m)) return;
      if (enabled) {
        m.emissive = new THREE.Color(spec.color || '#fff2de');
        m.emissiveIntensity = spec.intensity ?? 0.65;
      } else {
        m.emissive = new THREE.Color(0x000000);
        m.emissiveIntensity = 0.0;
      }
      m.needsUpdate = true;
    });
  });
}

function applyLightingMode(mode) {
  lightingMode = mode;
  const lcfg = viewerConfig.lighting || null;
  const lmCfg = lcfg?.lamps_mode || null;
  const btn = document.getElementById('btn-lighting-mode');

  // Default daytime sky
  const dayBg = new THREE.Color(0xdce3ea);
  const duskBg = new THREE.Color(lmCfg?.background || '#1a2232');

  if (mode === 'lamps' && lightRig.lampLights.length > 0) {
    scene.background = duskBg;
    if (scene.fog) scene.fog.color.copy(duskBg);
    if (lightRig.ambient) lightRig.ambient.intensity = lmCfg?.ambient_intensity ?? 0.14;
    if (lightRig.hemi) {
      lightRig.hemi.color.set(lmCfg?.hemi_sky || '#9bb0cc');
      lightRig.hemi.groundColor.set(lmCfg?.hemi_ground || '#5c4a38');
      lightRig.hemi.intensity = lmCfg?.hemi_intensity ?? 0.22;
    }
    if (lightRig.exteriorSun) { lightRig.exteriorSun.intensity = 0.05; lightRig.exteriorSun.castShadow = false; }
    if (lightRig.baySun) { lightRig.baySun.intensity = 0.0; lightRig.baySun.castShadow = false; }
    if (lightRig.baySkyFill) { lightRig.baySkyFill.intensity = 0.18; }
    if (lightRig.diningArchway) { lightRig.diningArchway.intensity = 0.28; lightRig.diningArchway.castShadow = false; }
    if (lightRig.roomBounce) { lightRig.roomBounce.intensity = 0.28; }
    lightRig.customSpotLights.forEach((sp) => { sp.intensity = 0.15; sp.castShadow = false; });
    lightRig.customPointLights.forEach((pt) => { pt.intensity = 0.20; });

    lightRig.lampLights.forEach((pl) => {
      pl.intensity = pl.userData.targetIntensity ?? 3.2;
      pl.castShadow = pl.userData.wantsShadow === true;
    });
    lightRig.lampGlowMeshes.forEach((b) => { b.visible = true; });
    setLampEmissiveGlow(true);

    renderer.toneMappingExposure = lmCfg?.exposure ?? 1.24;
    if (btn) {
      btn.textContent = lmCfg?.label || '🪔 Evening Lamps';
      btn.classList.remove('warm-active');
      btn.classList.add('lamps-active');
    }
  } else if (mode === 'bright') {
    scene.background = dayBg;
    if (scene.fog) scene.fog.color.copy(dayBg);
    if (lightRig.ambient) lightRig.ambient.intensity = 1.15;
    if (lightRig.hemi) {
      lightRig.hemi.color.set(lcfg?.hemi_sky || '#ffffff');
      lightRig.hemi.groundColor.set(lcfg?.hemi_ground || '#444455');
      lightRig.hemi.intensity = 0.85;
    }
    if (lightRig.exteriorSun) { lightRig.exteriorSun.intensity = 0.65; lightRig.exteriorSun.castShadow = false; }
    if (lightRig.baySun) { lightRig.baySun.intensity = 1.6; lightRig.baySun.castShadow = false; }
    if (lightRig.baySkyFill) lightRig.baySkyFill.intensity = 1.6;
    if (lightRig.diningArchway) { lightRig.diningArchway.intensity = 1.4; lightRig.diningArchway.castShadow = false; }
    if (lightRig.roomBounce) lightRig.roomBounce.intensity = 1.4;
    lightRig.customSpotLights.forEach((sp) => { sp.intensity = 1.4; sp.castShadow = false; });
    lightRig.customPointLights.forEach((pt) => { pt.intensity = 1.4; });

    lightRig.lampLights.forEach((pl) => { pl.intensity = 0.0; pl.castShadow = false; });
    lightRig.lampGlowMeshes.forEach((b) => { b.visible = false; });
    setLampEmissiveGlow(false);

    renderer.toneMappingExposure = 1.15;
    if (btn) {
      btn.textContent = '💡 Bright Flat';
      btn.classList.remove('warm-active', 'lamps-active');
    }
  } else {
    scene.background = dayBg;
    if (scene.fog) scene.fog.color.copy(dayBg);
    if (lightRig.ambient) lightRig.ambient.intensity = lcfg ? (lcfg.ambient_intensity ?? 0.34) : 0.65;
    if (lightRig.hemi) {
      lightRig.hemi.color.set(lcfg?.hemi_sky || '#ffffff');
      lightRig.hemi.groundColor.set(lcfg?.hemi_ground || '#444455');
      lightRig.hemi.intensity = lcfg ? (lcfg.hemi_intensity ?? 0.52) : 0.40;
    }
    if (lightRig.exteriorSun) { lightRig.exteriorSun.intensity = lcfg ? (lcfg.exterior_sun_intensity ?? 0.55) : 1.25; lightRig.exteriorSun.castShadow = !lcfg; }
    if (lightRig.baySun && lcfg?.bay_sun) {
      lightRig.baySun.intensity = lcfg.bay_sun.intensity ?? 4.2;
      lightRig.baySun.castShadow = lcfg.bay_sun.cast_shadow !== false;
    }
    if (lightRig.baySkyFill && lcfg?.bay_sky_fill) lightRig.baySkyFill.intensity = lcfg.bay_sky_fill.intensity ?? 2.4;
    if (lightRig.diningArchway && lcfg?.dining_archway) {
      lightRig.diningArchway.intensity = lcfg.dining_archway.intensity ?? 3.0;
      lightRig.diningArchway.castShadow = lcfg.dining_archway.cast_shadow !== false;
    }
    if (lightRig.roomBounce && lcfg?.room_bounce) lightRig.roomBounce.intensity = lcfg.room_bounce.intensity ?? 1.05;
    lightRig.customSpotLights.forEach((sp) => { sp.intensity = sp.userData.naturalIntensity ?? 2.8; sp.castShadow = sp.userData.wantsShadow === true; });
    lightRig.customPointLights.forEach((pt) => { pt.intensity = pt.userData.naturalIntensity ?? 1.5; });

    lightRig.lampLights.forEach((pl) => { pl.intensity = 0.0; pl.castShadow = false; });
    lightRig.lampGlowMeshes.forEach((b) => { b.visible = false; });
    setLampEmissiveGlow(false);

    renderer.toneMappingExposure = lcfg ? (lcfg.exposure ?? 1.18) : 1.05;
    if (btn) {
      btn.textContent = lcfg?.label || '☀️ Daylight';
      btn.classList.remove('lamps-active');
      btn.classList.add('warm-active');
    }
  }
}

function cycleLightingMode() {
  const hasLamps = lightRig.lampLights.length > 0;
  const order = hasLamps ? LIGHTING_CYCLE : ['natural', 'bright'];
  const idx = order.indexOf(lightingMode);
  applyLightingMode(order[(idx + 1) % order.length]);
}

// --- Walking Mode Engine (WASD + Mouse Look + 3D Wall/Furniture Collisions + Height + Zoom) ---
function formatFeetInches(inches) {
  const rounded = Math.round(inches);
  const ft = Math.floor(rounded / 12);
  const rem = rounded % 12;
  return `${ft}'${rem}" (${rounded}")`;
}

function applyWalkCameraOrientation() {
  camera.rotation.order = 'YXZ';
  camera.rotation.y = walkYaw;
  camera.rotation.x = walkPitch;
  camera.rotation.z = 0;
}

function updateWalkHUD() {
  if (!isWalkMode) return;
  const poseTag = walkEyeHeight <= 46 ? ' Seated' : (walkEyeHeight >= 70 ? ' Tall' : '');
  if (walkHudHeight) walkHudHeight.textContent = `Eye: ${formatFeetInches(walkEyeHeight)}${poseTag}`;
  const zoomMult = WALK_BASE_FOV / Math.max(15, walkFov);
  if (walkHudZoom) walkHudZoom.textContent = `Zoom: ${zoomMult.toFixed(1)}× (${Math.round(walkFov)}°)`;
  if (walkHudLock) {
    walkHudLock.textContent = isPointerLocked
      ? 'Mouse Locked · F: Inspect · Esc: Cursor'
      : 'Click view to look · Drag ok · Shift+Click: Inspect';
  }
  if (walkBanner) {
    walkBanner.style.display = isPointerLocked ? 'none' : 'block';
  }
}

function getModelFrame() {
  if (modelBounds && !modelBounds.isEmpty()) {
    const center = new THREE.Vector3();
    const size = new THREE.Vector3();
    modelBounds.getCenter(center);
    modelBounds.getSize(size);
    const maxDim = Math.max(size.x, size.y, size.z, 24.0);
    return { center, size, maxDim, minY: modelBounds.min.y };
  }
  return {
    center: new THREE.Vector3(0, 50, 0),
    size: new THREE.Vector3(240, 120, 240),
    maxDim: 240.0,
    minY: 0.0,
  };
}

function setOrbitView(preset) {
  if (preset === 'reset' && viewerConfig.orbit_spawn) {
    restoreCameraPose(viewerConfig.orbit_spawn);
    debounceCameraSync();
    return;
  }
  const { center, maxDim } = getModelFrame();
  const dist = maxDim * 1.35;
  if (preset === 'top') {
    camera.position.set(center.x, center.y + dist * 1.25, center.z + 0.1);
  } else if (preset === 'front') {
    camera.position.set(center.x, center.y + maxDim * 0.15, center.z + dist);
  } else if (preset === 'iso') {
    camera.position.set(center.x + dist * 0.72, center.y + dist * 0.52, center.z + dist * 0.72);
  } else {
    camera.position.set(center.x + dist * 0.80, center.y + dist * 0.58, center.z + dist * 0.80);
  }
  controls.target.copy(center);
  controls.update();
  debounceCameraSync();
}

function respawnWalkPose() {
  const sp = viewerConfig.walk_spawn || {};
  const frame = getModelFrame();
  walkFloorY = sp.floor_y ?? Math.max(0.0, frame.minY);
  walkEyeHeight = sp.eye_height ?? 64.0;
  walkTargetEyeHeight = walkEyeHeight;
  walkYaw = THREE.MathUtils.degToRad(sp.yaw_deg ?? 0.0);
  walkPitch = THREE.MathUtils.degToRad(sp.pitch_deg ?? -4.0);
  walkFov = sp.fov ?? WALK_BASE_FOV;
  walkTargetFov = walkFov;

  camera.position.set(
    sp.x ?? frame.center.x,
    walkFloorY + walkEyeHeight,
    sp.z ?? (frame.center.z + Math.min(120.0, frame.maxDim * 0.35))
  );
  camera.fov = walkFov;
  camera.updateProjectionMatrix();
  applyWalkCameraOrientation();
  updateWalkHUD();
  debounceCameraSync();
}

function rebuildCollidableMeshes() {
  collidableMeshes = [];
  if (!currentMeshGroup) return;
  currentMeshGroup.traverse((child) => {
    if (!child.isMesh || child.userData.isHelperOutline || !child.visible) return;
    if (child.userData.effectiveState === 'xray' || child.userData.effectiveState === 'hidden') return;
    const nm = getMeshDisplayName(child).toLowerCase();
    // Skip tiny floor pads, hangers, smoke detectors, ceiling AV, curtains (walk past drapes slightly)
    if (nm.includes('felt_pad') || nm.includes('_pad') || nm.includes('hanger') || nm.includes('caster') || nm.includes('ceiling_') || nm.includes('curtain_rod') || nm.includes('clip_ring') || nm.includes('floor') || nm.includes('ground')) {
      return;
    }
    collidableMeshes.push(child);
  });
}

function isPositionBlocked(nextX, nextZ) {
  if (collidableMeshes.length === 0) return false;
  const curX = camera.position.x;
  const curZ = camera.position.z;
  const dx = nextX - curX;
  const dz = nextZ - curZ;
  const stepDist = Math.hypot(dx, dz);
  if (stepDist < 1e-5) return false;

  const baseAngle = Math.atan2(dz, dx);
  const probeAngles = [0, 0.45, -0.45, 0.95, -0.95];
  const probeHeights = [walkFloorY + 18.0, walkFloorY + 46.0];
  const maxCheck = stepDist + WALK_RADIUS;
  const origin = new THREE.Vector3();
  const dir = new THREE.Vector3();

  for (const py of probeHeights) {
    origin.set(curX, py, curZ);
    for (const da of probeAngles) {
      const a = baseAngle + da;
      dir.set(Math.cos(a), 0, Math.sin(a));
      walkRaycaster.set(origin, dir);
      walkRaycaster.near = 0.5;
      walkRaycaster.far = maxCheck;
      const hits = walkRaycaster.intersectObjects(collidableMeshes, false);
      if (hits.length > 0 && hits[0].distance < (da === 0 ? maxCheck : WALK_RADIUS + stepDist * 0.5)) {
        return true;
      }
    }
  }
  return false;
}

function enterWalkMode(useSpawn = false) {
  isWalkMode = true;
  controls.enabled = false;
  keysPressed.clear();

  const sp = viewerConfig.walk_spawn || {};
  const frame = getModelFrame();
  walkFloorY = sp.floor_y ?? Math.max(0.0, frame.minY);

  // Check if current camera is outside or high above the model -> teleport cleanly to walk spawn
  const refX = sp.x ?? frame.center.x;
  const refZ = sp.z ?? frame.center.z;
  const maxReach = Math.max(240.0, frame.maxDim * 1.25);
  const outsideRoom = useSpawn || camera.position.y > walkFloorY + 110 || camera.position.y < walkFloorY + 5 || Math.hypot(camera.position.x - refX, camera.position.z - refZ) > maxReach;
  if (outsideRoom) {
    respawnWalkPose();
  } else {
    const dir = new THREE.Vector3();
    camera.getWorldDirection(dir);
    walkYaw = Math.atan2(-dir.x, -dir.z);
    walkPitch = Math.max(-1.42, Math.min(1.42, Math.asin(Math.max(-0.99, Math.min(0.99, dir.y)))));
    walkEyeHeight = Math.max(34.0, Math.min(84.0, camera.position.y - walkFloorY));
    walkTargetEyeHeight = walkEyeHeight;
    walkFov = Math.max(20.0, Math.min(88.0, camera.fov));
    walkTargetFov = walkFov;
    camera.position.y = walkFloorY + walkEyeHeight;
    applyWalkCameraOrientation();
  }

  const btnWalk = document.getElementById('btn-walk-mode');
  if (btnWalk) {
    btnWalk.classList.add('active');
    btnWalk.textContent = '🚶 Walking (On)';
  }
  const orbitBtns = document.getElementById('orbit-preset-btns');
  const walkBtns = document.getElementById('walk-preset-btns');
  const helpEl = document.getElementById('control-help-text');
  if (orbitBtns) orbitBtns.style.display = 'none';
  if (walkBtns) walkBtns.style.display = 'grid';
  if (helpEl) helpEl.innerHTML = '<small>Click view: Mouse Look · WASD: Walk (Shift: Fast) · ↑↓: Eye Height · Q/E: Zoom · V: Orbit</small>';
  if (walkCrosshair) walkCrosshair.style.display = 'block';
  if (walkHud) walkHud.style.display = 'flex';
  updateWalkHUD();
}

function exitWalkMode() {
  if (document.pointerLockElement === renderer.domElement) {
    document.exitPointerLock();
  }
  isWalkMode = false;
  isPointerLocked = false;
  isWalkDragging = false;
  keysPressed.clear();

  // Hand off smoothly to OrbitControls looking right at what user was facing!
  const dir = new THREE.Vector3();
  camera.getWorldDirection(dir);
  controls.target.copy(camera.position).addScaledVector(dir, 75.0);
  controls.enabled = true;
  controls.update();

  const btnWalk = document.getElementById('btn-walk-mode');
  if (btnWalk) {
    btnWalk.classList.remove('active');
    btnWalk.textContent = '🚶 Walk Mode';
  }
  const orbitBtns = document.getElementById('orbit-preset-btns');
  const walkBtns = document.getElementById('walk-preset-btns');
  const helpEl = document.getElementById('control-help-text');
  if (orbitBtns) orbitBtns.style.display = 'grid';
  if (walkBtns) walkBtns.style.display = 'none';
  if (helpEl) helpEl.innerHTML = '<small>Drag: Orbit · Right/Shift+Drag: Pan · Ctrl+Drag: Box Comment · Scroll: Zoom</small>';
  if (walkCrosshair) walkCrosshair.style.display = 'none';
  if (walkBanner) walkBanner.style.display = 'none';
  if (walkHud) walkHud.style.display = 'none';
  debounceCameraSync();
}

function updateWalkStep(dt) {
  if (!isWalkMode) return;
  let moved = false;

  // 1. Horizontal WASD movement along yaw plane
  let fwd = 0;
  let strafe = 0;
  if (keysPressed.has('KeyW')) fwd += 1;
  if (keysPressed.has('KeyS')) fwd -= 1;
  if (keysPressed.has('KeyD')) strafe += 1;
  if (keysPressed.has('KeyA')) strafe -= 1;

  if (fwd !== 0 || strafe !== 0) {
    const len = Math.hypot(fwd, strafe);
    fwd /= len;
    strafe /= len;
    const speed = WALK_SPEED * (keysPressed.has('ShiftLeft') || keysPressed.has('ShiftRight') ? WALK_SPRINT_MULT : 1.0);
    const sinY = Math.sin(walkYaw);
    const cosY = Math.cos(walkYaw);
    // Forward vector is (-sinY, 0, -cosY); Right vector is (cosY, 0, -sinY)
    const dx = (-sinY * fwd + cosY * strafe) * speed * dt;
    const dz = (-cosY * fwd - sinY * strafe) * speed * dt;

    // Independent X and Z collision resolution gives smooth wall-sliding!
    if (Math.abs(dx) > 1e-5 && !isPositionBlocked(camera.position.x + dx, camera.position.z)) {
      camera.position.x += dx;
      moved = true;
    }
    if (Math.abs(dz) > 1e-5 && !isPositionBlocked(camera.position.x, camera.position.z + dz)) {
      camera.position.z += dz;
      moved = true;
    }
  }

  // 2. Eye Height (Up / Down Arrows)
  const heightSpeed = 30.0;
  if (keysPressed.has('ArrowUp')) {
    walkTargetEyeHeight = Math.min(84.0, walkTargetEyeHeight + heightSpeed * dt);
  }
  if (keysPressed.has('ArrowDown')) {
    walkTargetEyeHeight = Math.max(34.0, walkTargetEyeHeight - heightSpeed * dt);
  }
  if (Math.abs(walkTargetEyeHeight - walkEyeHeight) > 0.02) {
    walkEyeHeight += (walkTargetEyeHeight - walkEyeHeight) * Math.min(1.0, dt * 12.0);
    camera.position.y = walkFloorY + walkEyeHeight;
    moved = true;
  }

  // 3. Smooth Zoom (Q = Zoom Out, E = Zoom In)
  const zoomSpeed = 42.0;
  if (keysPressed.has('KeyE')) {
    walkTargetFov = Math.max(20.0, walkTargetFov - zoomSpeed * dt);
  }
  if (keysPressed.has('KeyQ')) {
    walkTargetFov = Math.min(88.0, walkTargetFov + zoomSpeed * dt);
  }
  if (Math.abs(walkTargetFov - walkFov) > 0.05) {
    walkFov += (walkTargetFov - walkFov) * Math.min(1.0, dt * 12.0);
    camera.fov = walkFov;
    camera.updateProjectionMatrix();
    moved = true;
  }

  if (moved) {
    updateWalkHUD();
    debounceCameraSync();
  }
}

function inspectCenterCrosshair() {
  if (!currentMeshGroup) return;
  raycaster.setFromCamera(new THREE.Vector2(0, 0), camera);
  const hits = raycaster.intersectObjects(getClickableMeshes(), false);
  if (hits.length > 0) {
    selectSingleComponent(hits[0].object);
  } else {
    deselectAllComponents();
  }
}

// --- Init Three.js Scene (Units: Inches) ---
async function init() {
  try {
    const cfgRes = await fetch('/api/config');
    if (cfgRes.ok) viewerConfig = await cfgRes.json();
  } catch (e) {
    viewerConfig = {};
  }

  scene = new THREE.Scene();
  scene.background = new THREE.Color(0xdce3ea);
  scene.fog = new THREE.FogExp2(0xdce3ea, 0.00028);

  camera = new THREE.PerspectiveCamera(50, window.innerWidth / window.innerHeight, 1.5, 15000);
  camera.position.set(650, 450, 650);

  renderer = new THREE.WebGLRenderer({
    antialias: true,
    powerPreference: 'high-performance',
    preserveDrawingBuffer: true, // Ensures reliable region snapshot capture!
  });
  renderer.setSize(window.innerWidth, window.innerHeight);
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.12;
  container.appendChild(renderer.domElement);

  controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.dampingFactor = 0.05;
  controls.target.set(0, 50, 40);
  controls.maxPolarAngle = Math.PI / 2 - 0.02;
  controls.minDistance = 12;
  controls.maxDistance = 5000;
  controls.mouseButtons = {
    LEFT: THREE.MOUSE.ROTATE,
    MIDDLE: THREE.MOUSE.ROTATE,
    RIGHT: THREE.MOUSE.PAN,
  };

  setupLightingRig();

  // Ground Grid
  const grid = new THREE.GridHelper(1600, 50, 0x94a3b8, 0xcfd8dc);
  grid.position.y = -0.1;
  scene.add(grid);

  // Event Listeners
  window.addEventListener('resize', onWindowResize);
  controls.addEventListener('end', debounceCameraSync);
  renderer.domElement.addEventListener('pointerdown', onPointerDown);
  window.addEventListener('pointermove', onPointerMove);
  window.addEventListener('pointerup', onPointerUp);
  renderer.domElement.addEventListener('wheel', onCanvasWheel, { passive: false });
  document.addEventListener('pointerlockchange', onPointerLockChange);
  renderer.domElement.addEventListener('contextmenu', (e) => {
    if (e.ctrlKey || isDraggingRegion) {
      e.preventDefault();
    }
  });

  setupUI();
  loadModel();
  loadComments();
  setupSSE();
  animate();
}

function onPointerLockChange() {
  isPointerLocked = (document.pointerLockElement === renderer.domElement);
  if (!isPointerLocked) {
    keysPressed.clear();
  }
  updateWalkHUD();
}

function onCanvasWheel(e) {
  if (!isWalkMode) return;
  e.preventDefault();
  walkTargetFov = Math.max(20.0, Math.min(88.0, walkTargetFov + e.deltaY * 0.04));
}

function onWindowResize() {
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight);
}

function animate() {
  requestAnimationFrame(animate);
  const dt = Math.min(0.05, clock.getDelta());
  if (isWalkMode) {
    updateWalkStep(dt);
  } else {
    controls.update();
  }
  renderer.render(scene, camera);
}

// --- Pointer Handling: Click, Shift+Click Multi-Select, and Ctrl+Drag 2D Rectangle ---
let pointerDownPos = { x: 0, y: 0 };
let isPointerDownOnCanvas = false;
let isDraggingRegion = false;
let regionStart = { x: 0, y: 0 };
let regionEnd = { x: 0, y: 0 };

function onPointerDown(e) {
  if (isWalkMode && isPointerLocked) {
    // Left click while locked inspects center crosshair if Shift held, else keeps looking
    if (e.button === 0 && e.shiftKey) {
      inspectCenterCrosshair();
    }
    return;
  }

  isPointerDownOnCanvas = true;
  pointerDownPos = { x: e.clientX, y: e.clientY };

  if (e.ctrlKey && e.button === 0) {
    e.preventDefault();
    isDraggingRegion = true;
    controls.enabled = false;
    regionStart = { x: e.clientX, y: e.clientY };
    regionEnd = { x: e.clientX, y: e.clientY };
    updateRegionBoxDOM();
    regionSelectBox.style.display = 'block';
    return;
  }

  if (isWalkMode && e.button === 0 && !e.shiftKey) {
    isWalkDragging = true;
  }
}

function onPointerMove(e) {
  if (isWalkMode && isPointerLocked) {
    const sens = 0.0022 * (walkFov / WALK_BASE_FOV);
    walkYaw -= e.movementX * sens;
    walkPitch = Math.max(-1.42, Math.min(1.42, walkPitch - e.movementY * sens));
    applyWalkCameraOrientation();
    debounceCameraSync();
    return;
  }

  if (isWalkMode && isWalkDragging) {
    const sens = 0.0038 * (walkFov / WALK_BASE_FOV);
    walkYaw -= e.movementX * sens;
    walkPitch = Math.max(-1.42, Math.min(1.42, walkPitch - e.movementY * sens));
    applyWalkCameraOrientation();
    debounceCameraSync();
    return;
  }

  if (!isDraggingRegion) return;
  regionEnd = { x: e.clientX, y: e.clientY };
  updateRegionBoxDOM();
}

function updateRegionBoxDOM() {
  const x0 = Math.min(regionStart.x, regionEnd.x);
  const y0 = Math.min(regionStart.y, regionEnd.y);
  const w = Math.abs(regionEnd.x - regionStart.x);
  const h = Math.abs(regionEnd.y - regionStart.y);
  regionSelectBox.style.left = `${x0}px`;
  regionSelectBox.style.top = `${y0}px`;
  regionSelectBox.style.width = `${w}px`;
  regionSelectBox.style.height = `${h}px`;
}

function onPointerUp(e) {
  if (isDraggingRegion) {
    isDraggingRegion = false;
    if (!isWalkMode) controls.enabled = true;
    regionSelectBox.style.display = 'none';
    const x0 = Math.min(regionStart.x, regionEnd.x);
    const y0 = Math.min(regionStart.y, regionEnd.y);
    const x1 = Math.max(regionStart.x, regionEnd.x);
    const y1 = Math.max(regionStart.y, regionEnd.y);
    isPointerDownOnCanvas = false;
    if ((x1 - x0) >= 12 && (y1 - y0) >= 12) {
      captureRegionDraft(x0, y0, x1, y1);
    }
    return;
  }

  if (isWalkDragging) {
    isWalkDragging = false;
  }

  if (!isPointerDownOnCanvas) return;
  isPointerDownOnCanvas = false;

  const dist = Math.hypot(e.clientX - pointerDownPos.x, e.clientY - pointerDownPos.y);
  if (dist > 5) return;

  // In Walk Mode (unlocked): plain click enters smooth video-game Pointer Lock!
  // Hold Shift+Click to select/inspect a component directly while unlocked.
  if (isWalkMode && !e.shiftKey) {
    if (renderer.domElement.requestPointerLock) {
      renderer.domElement.requestPointerLock();
    }
    return;
  }

  const rect = renderer.domElement.getBoundingClientRect();
  mouse.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
  mouse.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;

  raycaster.setFromCamera(mouse, camera);
  if (!currentMeshGroup) return;

  const clickableMeshes = getClickableMeshes();
  const intersects = raycaster.intersectObjects(clickableMeshes, false);
  if (intersects.length > 0) {
    const hitMesh = intersects[0].object;
    if (e.shiftKey && !isWalkMode) {
      toggleSelectComponent(hitMesh);
    } else {
      selectSingleComponent(hitMesh);
    }
  } else if (!e.shiftKey) {
    deselectAllComponents();
  }
}

function getClickableMeshes() {
  const meshes = [];
  if (!currentMeshGroup) return meshes;
  currentMeshGroup.traverse((child) => {
    if (child.isMesh && !child.userData.isHelperOutline && child.visible && child.userData.isClickable !== false) {
      meshes.push(child);
    }
  });
  return meshes;
}

// --- 2D Rectangle Snapshot + Dense 256-Ray 3D Component Detector ---
function captureRegionDraft(x0, y0, x1, y1) {
  const rect = renderer.domElement.getBoundingClientRect();
  const cx0 = Math.max(0, Math.min(rect.width, x0 - rect.left));
  const cy0 = Math.max(0, Math.min(rect.height, y0 - rect.top));
  const cx1 = Math.max(0, Math.min(rect.width, x1 - rect.left));
  const cy1 = Math.max(0, Math.min(rect.height, y1 - rect.top));
  const rw = cx1 - cx0;
  const rh = cy1 - cy0;
  if (rw < 10 || rh < 10) return;

  // 1. Render a clean frame (temporarily clear selection highlights so snapshot shows true colors)
  const prevSelection = [...selectedMeshes];
  prevSelection.forEach(_restoreMeshVisual);
  renderer.render(scene, camera);

  const srcCanvas = renderer.domElement;
  const scaleX = srcCanvas.width / rect.width;
  const scaleY = srcCanvas.height / rect.height;

  // 2a. Cropped high-res JPEG of the dragged rectangle
  const sx = Math.round(cx0 * scaleX);
  const sy = Math.round(cy0 * scaleY);
  const sw = Math.max(1, Math.round(rw * scaleX));
  const sh = Math.max(1, Math.round(rh * scaleY));

  const cropCanvas = document.createElement('canvas');
  const maxCropDim = 960;
  const cropScale = Math.min(1, maxCropDim / Math.max(sw, sh));
  cropCanvas.width = Math.max(1, Math.round(sw * cropScale));
  cropCanvas.height = Math.max(1, Math.round(sh * cropScale));
  const cctx = cropCanvas.getContext('2d');
  cctx.drawImage(srcCanvas, sx, sy, sw, sh, 0, 0, cropCanvas.width, cropCanvas.height);
  const cropDataUrl = cropCanvas.toDataURL('image/jpeg', 0.9);

  // 2b. Full-viewport context JPEG (max 1000px wide) with cyan rectangle drawn on top
  const ctxCanvas = document.createElement('canvas');
  const maxCtxW = 1000;
  const ctxScale = Math.min(1, maxCtxW / srcCanvas.width);
  ctxCanvas.width = Math.max(1, Math.round(srcCanvas.width * ctxScale));
  ctxCanvas.height = Math.max(1, Math.round(srcCanvas.height * ctxScale));
  const fctx = ctxCanvas.getContext('2d');
  fctx.drawImage(srcCanvas, 0, 0, ctxCanvas.width, ctxCanvas.height);
  fctx.strokeStyle = '#38bdf8';
  fctx.lineWidth = Math.max(2, Math.round(3 * ctxScale));
  fctx.strokeRect(sx * ctxScale, sy * ctxScale, sw * ctxScale, sh * ctxScale);
  const contextDataUrl = ctxCanvas.toDataURL('image/jpeg', 0.85);

  // 3. Cast a 16x16 (256 rays) grid across the 2D rectangle to identify all visible components & exact 3D bounds!
  const clickableMeshes = getClickableMeshes();
  const gridN = 16;
  const totalRays = gridN * gridN;
  const hitStats = new Map(); // name -> { mesh, scope, hits, sumX, sumY, sumZ, min, max }
  let allMin = [Infinity, Infinity, Infinity];
  let allMax = [-Infinity, -Infinity, -Infinity];
  let totalHits = 0;
  let allSum = [0, 0, 0];

  for (let iy = 0; iy < gridN; iy++) {
    const py = cy0 + ((iy + 0.5) / gridN) * rh;
    const ndcY = -(py / rect.height) * 2 + 1;
    for (let ix = 0; ix < gridN; ix++) {
      const px = cx0 + ((ix + 0.5) / gridN) * rw;
      const ndcX = (px / rect.width) * 2 - 1;
      raycaster.setFromCamera(new THREE.Vector2(ndcX, ndcY), camera);
      const hits = raycaster.intersectObjects(clickableMeshes, false);
      if (hits.length === 0) continue;

      const hit = hits[0];
      const mesh = hit.object;
      const name = getMeshDisplayName(mesh);
      const scope = getMeshScope(mesh);
      const pt = hit.point;

      totalHits += 1;
      allSum[0] += pt.x; allSum[1] += pt.y; allSum[2] += pt.z;
      allMin[0] = Math.min(allMin[0], pt.x); allMin[1] = Math.min(allMin[1], pt.y); allMin[2] = Math.min(allMin[2], pt.z);
      allMax[0] = Math.max(allMax[0], pt.x); allMax[1] = Math.max(allMax[1], pt.y); allMax[2] = Math.max(allMax[2], pt.z);

      if (!hitStats.has(name)) {
        hitStats.set(name, {
          mesh,
          name,
          scope,
          hits: 0,
          sum: [0, 0, 0],
          min: [pt.x, pt.y, pt.z],
          max: [pt.x, pt.y, pt.z],
        });
      }
      const st = hitStats.get(name);
      st.hits += 1;
      st.sum[0] += pt.x; st.sum[1] += pt.y; st.sum[2] += pt.z;
      st.min[0] = Math.min(st.min[0], pt.x); st.min[1] = Math.min(st.min[1], pt.y); st.min[2] = Math.min(st.min[2], pt.z);
      st.max[0] = Math.max(st.max[0], pt.x); st.max[1] = Math.max(st.max[1], pt.y); st.max[2] = Math.max(st.max[2], pt.z);
    }
  }

  const detected = Array.from(hitStats.values())
    .sort((a, b) => {
      // Prioritize in-scope components first, then by coverage
      if (a.scope !== b.scope) return a.scope === 'in-scope' ? -1 : 1;
      return b.hits - a.hits;
    })
    .map((st) => ({
      name: st.name,
      scope: st.scope,
      coverage_pct: Number(((st.hits / totalRays) * 100).toFixed(1)),
      centroid_3d: st.sum.map(v => Number((v / st.hits).toFixed(2))),
      bbox_3d: {
        min: st.min.map(v => Number(v.toFixed(2))),
        max: st.max.map(v => Number(v.toFixed(2))),
      },
      _mesh: st.mesh,
    }));

  // Default selected components in the draft: all detected in-scope components (or top 3 if only reference hit)
  const inScopeDetected = detected.filter(d => d.scope !== 'out-of-scope');
  const activeComps = (inScopeDetected.length > 0 ? inScopeDetected : detected.slice(0, 3)).map(d => d.name);

  // Highlight detected components subtly in 3D so user gets instant visual confirmation!
  selectedMeshes = detected.filter(d => activeComps.includes(d.name)).map(d => d._mesh);
  selectedMeshes.forEach(_applySelectedHighlight);
  updateInspectorUI();

  pendingRegionDraft = {
    cropDataUrl,
    contextDataUrl,
    components: activeComps,
    detected_components: detected.map(({ _mesh, ...rest }) => rest),
    camera: getCameraSnapshotData(),
    region: {
      rect_px: [Math.round(cx0), Math.round(cy0), Math.round(cx1), Math.round(cy1)],
      rect_norm: [
        Number((cx0 / rect.width).toFixed(4)),
        Number((cy0 / rect.height).toFixed(4)),
        Number((cx1 / rect.width).toFixed(4)),
        Number((cy1 / rect.height).toFixed(4)),
      ],
      hit_bbox_3d: totalHits > 0
        ? { min: allMin.map(v => Number(v.toFixed(2))), max: allMax.map(v => Number(v.toFixed(2))) }
        : null,
      hit_centroid_3d: totalHits > 0
        ? allSum.map(v => Number((v / totalHits).toFixed(2)))
        : null,
    },
  };

  renderRegionComposerUI();
}

function renderRegionComposerUI() {
  const card = document.getElementById('region-composer-card');
  if (!pendingRegionDraft) {
    card.style.display = 'none';
    return;
  }
  card.style.display = 'block';
  document.getElementById('region-crop-preview').src = pendingRegionDraft.cropDataUrl;

  const chipsEl = document.getElementById('region-detected-chips');
  chipsEl.innerHTML = '';
  if (pendingRegionDraft.components.length === 0) {
    chipsEl.innerHTML = '<span style="font-size:11px;color:#64748b;">No components intersected (snapshot + camera still attached)</span>';
  } else {
    pendingRegionDraft.components.forEach((cname) => {
      const chip = document.createElement('span');
      chip.className = 'comp-chip';
      chip.title = 'Click × to exclude component from this comment';
      chip.innerHTML = `${escapeHtml(cname)} <span class="chip-x">×</span>`;
      chip.addEventListener('click', (ev) => {
        ev.stopPropagation();
        pendingRegionDraft.components = pendingRegionDraft.components.filter(c => c !== cname);
        renderRegionComposerUI();
      });
      chipsEl.appendChild(chip);
    });
  }

  const input = document.getElementById('region-comment-input');
  input.focus();
}

function cancelRegionDraft() {
  pendingRegionDraft = null;
  document.getElementById('region-comment-input').value = '';
  document.getElementById('region-composer-card').style.display = 'none';
}

async function saveRegionComment() {
  if (!pendingRegionDraft) return;
  const input = document.getElementById('region-comment-input');
  const text = input.value.trim();
  if (!text) return;

  const btn = document.getElementById('btn-save-region-comment');
  btn.disabled = true;
  btn.textContent = 'Saving...';
  try {
    const res = await fetch('/api/comments', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        kind: 'region',
        components: pendingRegionDraft.components,
        text,
        camera: pendingRegionDraft.camera,
        region: pendingRegionDraft.region,
        detected_components: pendingRegionDraft.detected_components,
        crop_image_b64: pendingRegionDraft.cropDataUrl,
        context_image_b64: pendingRegionDraft.contextDataUrl,
      }),
    });
    if (res.ok) {
      cancelRegionDraft();
      const body = document.getElementById('comments-body');
      const chev = document.getElementById('comments-chevron');
      if (body) body.style.display = 'flex';
      if (chev) chev.style.transform = 'rotate(0deg)';
      await loadComments();
    }
  } finally {
    btn.disabled = false;
    btn.textContent = '💬 Save Region Comment';
  }
}

// --- Selection Management ---
function selectSingleComponent(mesh) {
  deselectAllComponents();
  selectedMeshes = [mesh];
  _applySelectedHighlight(mesh);
  updateInspectorUI();
}

function toggleSelectComponent(mesh) {
  const idx = selectedMeshes.indexOf(mesh);
  if (idx >= 0) {
    _restoreMeshVisual(mesh);
    selectedMeshes.splice(idx, 1);
  } else {
    selectedMeshes.push(mesh);
    _applySelectedHighlight(mesh);
  }
  updateInspectorUI();
}

function selectComponentsByNames(names) {
  if (!currentMeshGroup || !names || names.length === 0) return;
  const wanted = new Set(names);
  const found = [];
  currentMeshGroup.traverse((child) => {
    if (child.isMesh && !child.userData.isHelperOutline && wanted.has(getMeshDisplayName(child))) {
      found.push(child);
    }
  });
  if (found.length === 0) return;
  deselectAllComponents();
  selectedMeshes = found;
  selectedMeshes.forEach(_applySelectedHighlight);
  updateInspectorUI();
}

function deselectAllComponents() {
  selectedMeshes.forEach(_restoreMeshVisual);
  selectedMeshes = [];
  updateInspectorUI();
}

function updateInspectorUI() {
  const emptyEl = document.getElementById('inspector-empty');
  const detailsEl = document.getElementById('inspector-details');
  const clearBtn = document.getElementById('btn-clear-selection');
  const titleEl = document.getElementById('inspect-title');
  const scopeBadge = document.getElementById('inspect-scope-badge');
  const chipsEl = document.getElementById('selected-chips');
  const jsonEl = document.getElementById('inspect-json');
  const btnCompVis = document.getElementById('btn-toggle-comp-vis');

  if (selectedMeshes.length === 0) {
    emptyEl.style.display = 'block';
    detailsEl.style.display = 'none';
    clearBtn.style.display = 'none';
    return;
  }

  emptyEl.style.display = 'none';
  detailsEl.style.display = 'block';
  clearBtn.style.display = 'inline-block';

  if (selectedMeshes.length === 1) {
    const mesh = selectedMeshes[0];
    const data = mesh.userData || {};
    const extras = data.extras || {};
    const name = getMeshDisplayName(mesh);
    const desc = extras.description || data.description || mesh.name || 'No description available.';
    const scope = getMeshScope(mesh);

    titleEl.textContent = name;
    if (scope === 'out-of-scope') {
      scopeBadge.textContent = 'REFERENCE';
      scopeBadge.style.background = 'rgba(255, 255, 255, 0.1)';
      scopeBadge.style.color = '#94a3b8';
    } else {
      scopeBadge.textContent = 'IN-SCOPE';
      scopeBadge.style.background = 'rgba(16, 185, 129, 0.2)';
      scopeBadge.style.color = '#10b981';
    }
    chipsEl.style.display = 'none';
    chipsEl.innerHTML = '';

    const metaToDisplay = Object.keys(extras).length > 0 ? extras : (Object.keys(data).length > 0 ? data : { name, description: desc });
    jsonEl.style.display = 'block';
    jsonEl.textContent = JSON.stringify(metaToDisplay, null, 2);

    const currState = mesh.userData.effectiveState || 'opaque';
    updateCompStateButton(btnCompVis, currState);
  } else {
    titleEl.textContent = `${selectedMeshes.length} Components Selected`;
    scopeBadge.textContent = 'MULTI';
    scopeBadge.style.background = 'rgba(56, 189, 248, 0.22)';
    scopeBadge.style.color = '#38bdf8';

    chipsEl.style.display = 'flex';
    chipsEl.innerHTML = '';
    selectedMeshes.forEach((m) => {
      const cname = getMeshDisplayName(m);
      const chip = document.createElement('span');
      chip.className = 'comp-chip';
      chip.title = 'Click × to remove from selection';
      chip.innerHTML = `${escapeHtml(cname)} <span class="chip-x">×</span>`;
      chip.addEventListener('click', (ev) => {
        ev.stopPropagation();
        toggleSelectComponent(m);
      });
      chipsEl.appendChild(chip);
    });

    jsonEl.style.display = 'none';
    const currState = selectedMeshes[0].userData.effectiveState || 'opaque';
    updateCompStateButton(btnCompVis, currState);
  }
}

// --- Comments API & Open Comments Zippy ---
async function loadComments() {
  try {
    const res = await fetch('/api/comments');
    if (!res.ok) return;
    const data = await res.json();
    openComments = data.open_comments || [];
    renderCommentsUI();
  } catch (e) {
    console.warn('Failed to load comments:', e);
  }
}

function renderCommentsUI() {
  const countEl = document.getElementById('open-comments-count');
  const listEl = document.getElementById('comments-list');

  countEl.textContent = String(openComments.length);
  if (openComments.length > 0) {
    countEl.style.background = 'rgba(56, 189, 248, 0.25)';
    countEl.style.color = '#38bdf8';
  } else {
    countEl.style.background = 'rgba(255, 255, 255, 0.1)';
    countEl.style.color = '#94a3b8';
  }

  if (openComments.length === 0) {
    listEl.innerHTML = '<p class="comments-empty">No open comments yet. Select components or Ctrl+Drag a box to add one.</p>';
    return;
  }

  listEl.innerHTML = '';
  openComments.forEach((cmt) => {
    const item = document.createElement('div');
    item.className = 'comment-item';

    // Region snapshot thumbnail (clicking jumps camera back to saved viewpoint & highlights components!)
    if (cmt.crop_image_url) {
      const thumbWrap = document.createElement('div');
      thumbWrap.className = 'comment-thumb-wrap';
      thumbWrap.title = 'Click to jump camera to this region & highlight components';
      const img = document.createElement('img');
      img.className = 'comment-thumb';
      img.src = cmt.crop_image_url;
      img.alt = 'Region snapshot';
      thumbWrap.appendChild(img);
      thumbWrap.addEventListener('click', (ev) => {
        ev.stopPropagation();
        if (cmt.camera) restoreCameraPose(cmt.camera);
        if (cmt.components && cmt.components.length > 0) selectComponentsByNames(cmt.components);
      });
      item.appendChild(thumbWrap);
    }

    if (cmt.components && cmt.components.length > 0) {
      const chipsDiv = document.createElement('div');
      chipsDiv.className = 'comment-item-chips';
      cmt.components.forEach((cname) => {
        const chip = document.createElement('span');
        chip.className = 'comp-chip';
        chip.textContent = cname;
        chip.title = 'Click to highlight target component(s) in 3D';
        chip.addEventListener('click', (ev) => {
          ev.stopPropagation();
          if (cmt.camera) restoreCameraPose(cmt.camera);
          selectComponentsByNames(cmt.components);
        });
        chipsDiv.appendChild(chip);
      });
      item.appendChild(chipsDiv);
    }

    if (editingCommentId === cmt.id) {
      const ta = document.createElement('textarea');
      ta.className = 'comment-textarea';
      ta.rows = 2;
      ta.value = cmt.text;
      item.appendChild(ta);

      const actions = document.createElement('div');
      actions.className = 'comment-item-actions';

      const btnSave = document.createElement('button');
      btnSave.className = 'comment-mini-btn save';
      btnSave.textContent = 'Save';
      btnSave.addEventListener('click', async (ev) => {
        ev.stopPropagation();
        const newText = ta.value.trim();
        if (!newText) return;
        const res = await fetch(`/api/comments/${encodeURIComponent(cmt.id)}`, {
          method: 'PUT',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ text: newText }),
        });
        if (res.ok) {
          editingCommentId = null;
          await loadComments();
        }
      });

      const btnCancel = document.createElement('button');
      btnCancel.className = 'comment-mini-btn';
      btnCancel.textContent = 'Cancel';
      btnCancel.addEventListener('click', (ev) => {
        ev.stopPropagation();
        editingCommentId = null;
        renderCommentsUI();
      });

      actions.appendChild(btnCancel);
      actions.appendChild(btnSave);
      item.appendChild(actions);
    } else {
      const textDiv = document.createElement('div');
      textDiv.className = 'comment-item-text';
      textDiv.textContent = cmt.text;
      item.appendChild(textDiv);

      const actions = document.createElement('div');
      actions.className = 'comment-item-actions';

      const btnEdit = document.createElement('button');
      btnEdit.className = 'comment-mini-btn';
      btnEdit.textContent = '✏️ Edit';
      btnEdit.addEventListener('click', (ev) => {
        ev.stopPropagation();
        editingCommentId = cmt.id;
        renderCommentsUI();
      });

      const btnDel = document.createElement('button');
      btnDel.className = 'comment-mini-btn danger';
      btnDel.textContent = '🗑️ Remove';
      btnDel.addEventListener('click', async (ev) => {
        ev.stopPropagation();
        const res = await fetch(`/api/comments/${encodeURIComponent(cmt.id)}`, { method: 'DELETE' });
        if (res.ok) {
          await loadComments();
        }
      });

      actions.appendChild(btnEdit);
      actions.appendChild(btnDel);
      item.appendChild(actions);
    }

    listEl.appendChild(item);
  });
}

async function submitNewComment() {
  const input = document.getElementById('comment-input');
  const text = input.value.trim();
  if (!text || selectedMeshes.length === 0) return;
  const components = selectedMeshes.map(getMeshDisplayName);
  const res = await fetch('/api/comments', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      kind: 'components',
      components,
      text,
      camera: getCameraSnapshotData(),
    }),
  });
  if (res.ok) {
    input.value = '';
    const body = document.getElementById('comments-body');
    const chev = document.getElementById('comments-chevron');
    if (body) body.style.display = 'flex';
    if (chev) chev.style.transform = 'rotate(0deg)';
    await loadComments();
  }
}

// --- Layers UI ---
function populateLayersUI(layersSet) {
  const layersContainer = document.getElementById('layers-list');
  layersContainer.innerHTML = '';
  const sortedLayers = Array.from(layersSet).sort();

  sortedLayers.forEach(layer => {
    if (!layerStates[layer]) layerStates[layer] = 'opaque';
    const currState = layerStates[layer];

    const item = document.createElement('div');
    item.className = 'layer-item';
    item.innerHTML = `
      <span class="layer-name">${layer}</span>
      <button class="vis-cycle-btn state-${currState}" data-layer="${layer}"></button>
    `;
    const btn = item.querySelector('button');
    updateStateButton(btn, currState);

    btn.addEventListener('click', (e) => {
      e.stopPropagation();
      const next = getNextState(layerStates[layer]);
      layerStates[layer] = next;
      updateStateButton(btn, next);

      const remaining = [];
      selectedMeshes.forEach((m) => {
        if (m.userData.layer === layer) _restoreMeshVisual(m);
        else remaining.push(m);
      });
      if (remaining.length !== selectedMeshes.length) {
        selectedMeshes = remaining;
        updateInspectorUI();
      }

      if (currentMeshGroup) {
        currentMeshGroup.traverse((child) => {
          if (child.isMesh && !child.userData.isHelperOutline && child.userData.layer === layer) {
            child.userData.compState = next;
            applyMeshState(child, next);
          }
        });
      }
    });

    layersContainer.appendChild(item);
  });
}

// --- Load GLB Model ---
function loadModel() {
  loadingOverlay.style.display = 'flex';
  loadingText.textContent = 'Loading 3D Model...';

  const url = `/api/model.glb?t=${Date.now()}`;
  loader.load(
    url,
    (gltf) => {
      deselectAllComponents();
      if (currentMeshGroup) {
        scene.remove(currentMeshGroup);
        currentMeshGroup.traverse((child) => {
          if (child.isMesh) {
            child.geometry.dispose();
            if (Array.isArray(child.material)) child.material.forEach(m => m.dispose());
            else if (child.material) child.material.dispose();
          }
        });
      }

      currentMeshGroup = gltf.scene;
      const layersSet = new Set();

      currentMeshGroup.traverse((child) => {
        if (child.isMesh) {
          if (child.parent && child.parent.userData && child.parent.userData.extras) {
            child.userData.extras = { ...child.parent.userData.extras, ...(child.userData.extras || {}) };
          }

          const extras = child.userData.extras || {};
          const layer = extras.layer || (extras.scope === 'out-of-scope' ? 'reference' : 'structure');
          child.userData.layer = layer;
          layersSet.add(layer);

          const nmLower = getMeshDisplayName(child).toLowerCase();
          const noShadowLamps = new Set((viewerConfig?.lighting?.lamps_mode?.lamp_no_shadow_meshes || []).map(s => s.toLowerCase()));
          let isGlassLike = nmLower.includes('glass') || nmLower.includes('window_pane');
          const isLampShade = noShadowLamps.has(nmLower);
          const isMirrorGlass = nmLower.includes('mirror') && nmLower.includes('glass');

          const prepareMat = (orig) => {
            const m = orig.clone();
            m.side = THREE.DoubleSide; // Prevents single-sided CAD / curtain faces from shading black!
            if (m.transparent || (typeof m.opacity === 'number' && m.opacity < 0.85)) {
              isGlassLike = true;
            }
            // Prevent harsh circular point-light specular blobs on window glass & baked-reflection mirrors!
            if (isMirrorGlass && 'roughness' in m) {
              m.roughness = Math.max(m.roughness ?? 0.5, 0.58);
              m.metalness = Math.min(m.metalness ?? 0.12, 0.14);
            } else if (isGlassLike && 'roughness' in m) {
              m.roughness = Math.max(m.roughness ?? 0.45, 0.50);
              m.metalness = 0.0;
            }
            m.needsUpdate = true;
            return m;
          };

          if (Array.isArray(child.material)) {
            child.userData.baseMaterial = child.material.map(prepareMat);
            child.material = child.userData.baseMaterial;
          } else if (child.material) {
            child.userData.baseMaterial = prepareMat(child.material);
            child.material = child.userData.baseMaterial;
          }

          // Let daylight pour through window glass AND let lamp lights diffuse cleanly out of shades!
          child.castShadow = !(isGlassLike || isLampShade);
          child.receiveShadow = !isLampShade;

          child.userData.compState = null;
          child.userData.effectiveState = 'opaque';
          child.userData.isClickable = true;
        }
      });

      scene.add(currentMeshGroup);
      modelBounds = new THREE.Box3().setFromObject(currentMeshGroup);
      populateLayersUI(layersSet);
      rebuildCollidableMeshes();
      setLampEmissiveGlow(lightingMode === 'lamps');

      if (!initialCameraApplied) {
        initialCameraApplied = true;
        if (viewerConfig.default_mode === 'walk') {
          enterWalkMode(true);
        } else if (viewerConfig.orbit_spawn) {
          restoreCameraPose(viewerConfig.orbit_spawn);
        } else {
          setOrbitView('iso');
        }
      }

      loadingOverlay.style.display = 'none';
    },
    (xhr) => {
      if (xhr.lengthComputable) {
        const percent = Math.round((xhr.loaded / xhr.total) * 100);
        loadingText.textContent = `Loading: ${percent}%`;
      }
    },
    (err) => {
      console.error('Error loading GLB:', err);
      loadingText.textContent = 'Error loading model';
      setTimeout(() => { loadingOverlay.style.display = 'none'; }, 2000);
    }
  );
}

// --- Camera Sync ---
let cameraSyncTimer = null;
function debounceCameraSync() {
  clearTimeout(cameraSyncTimer);
  cameraSyncTimer = setTimeout(syncCameraToServer, 400);
}

async function syncCameraToServer() {
  try {
    await fetch('/api/camera', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(getCameraSnapshotData()),
    });
  } catch (e) {
    // ignore transient network errors
  }
}

// --- SSE Live Reload ---
function setupSSE() {
  const eventSource = new EventSource('/api/events');
  eventSource.onmessage = (event) => {
    try {
      const data = JSON.parse(event.data);
      if (data.event === 'model_updated') {
        loadModel();
      } else if (data.event === 'comments_updated') {
        loadComments();
      }
    } catch (e) {
      console.error('SSE parse error:', e);
    }
  };
}

// --- UI Event Bindings ---
function setupUI() {
  document.getElementById('btn-clear-selection').addEventListener('click', (e) => {
    e.stopPropagation();
    deselectAllComponents();
  });

  document.getElementById('btn-cancel-region').addEventListener('click', (e) => {
    e.stopPropagation();
    cancelRegionDraft();
  });

  document.getElementById('btn-save-region-comment').addEventListener('click', (e) => {
    e.stopPropagation();
    saveRegionComment();
  });

  document.getElementById('region-comment-input').addEventListener('keydown', (e) => {
    if ((e.metaKey || e.ctrlKey) && e.key === 'Enter') {
      e.preventDefault();
      saveRegionComment();
    }
  });

  const isTyping = () => {
    const el = document.activeElement;
    return el && (el.tagName === 'TEXTAREA' || el.tagName === 'INPUT');
  };

  window.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') {
      if (pendingRegionDraft) {
        cancelRegionDraft();
      } else if (!isTyping() && !isPointerLocked) {
        deselectAllComponents();
      }
      return;
    }

    if (isTyping()) return;

    // Hotkey V: Toggle Walk Mode <-> Orbit Mode
    if (e.code === 'KeyV' && !e.metaKey && !e.ctrlKey && !e.altKey) {
      e.preventDefault();
      if (isWalkMode) exitWalkMode();
      else enterWalkMode(false);
      return;
    }

    // Hotkey L: Cycle Lighting Mode (Daylight -> Evening Lamps -> Bright Flat)
    if (e.code === 'KeyL' && !e.metaKey && !e.ctrlKey && !e.altKey) {
      e.preventDefault();
      cycleLightingMode();
      return;
    }

    if (isWalkMode) {
      if (['KeyW', 'KeyA', 'KeyS', 'KeyD', 'KeyQ', 'KeyE', 'ArrowUp', 'ArrowDown', 'ShiftLeft', 'ShiftRight'].includes(e.code)) {
        e.preventDefault();
        keysPressed.add(e.code);
      } else if (e.code === 'KeyF') {
        e.preventDefault();
        inspectCenterCrosshair();
      } else if (e.code === 'KeyR') {
        e.preventDefault();
        walkTargetFov = WALK_BASE_FOV;
        walkTargetEyeHeight = (viewerConfig.walk_spawn && viewerConfig.walk_spawn.eye_height) || 64.0;
      } else if (e.code === 'Digit1') {
        walkTargetEyeHeight = 42.0; // Seated eye height (3'6")
      } else if (e.code === 'Digit2') {
        walkTargetEyeHeight = 64.0; // Standing eye height (5'4")
      } else if (e.code === 'Digit3') {
        walkTargetEyeHeight = 72.0; // Tall standing eye height (6'0")
      }
    }
  });

  window.addEventListener('keyup', (e) => {
    keysPressed.delete(e.code);
  });

  window.addEventListener('blur', () => {
    keysPressed.clear();
    isWalkDragging = false;
  });

  document.getElementById('btn-walk-mode').addEventListener('click', (e) => {
    e.stopPropagation();
    if (isWalkMode) exitWalkMode();
    else enterWalkMode(false);
  });

  document.getElementById('btn-lighting-mode').addEventListener('click', (e) => {
    e.stopPropagation();
    cycleLightingMode();
  });

  document.getElementById('btn-walk-seat').addEventListener('click', (e) => {
    e.stopPropagation();
    walkTargetEyeHeight = 42.0;
  });

  document.getElementById('btn-walk-stand').addEventListener('click', (e) => {
    e.stopPropagation();
    walkTargetEyeHeight = 64.0;
  });

  document.getElementById('btn-walk-tall').addEventListener('click', (e) => {
    e.stopPropagation();
    walkTargetEyeHeight = 72.0;
  });

  document.getElementById('btn-walk-reset').addEventListener('click', (e) => {
    e.stopPropagation();
    respawnWalkPose();
  });

  document.getElementById('btn-add-comment').addEventListener('click', (e) => {
    e.stopPropagation();
    submitNewComment();
  });

  document.getElementById('comment-input').addEventListener('keydown', (e) => {
    if ((e.metaKey || e.ctrlKey) && e.key === 'Enter') {
      e.preventDefault();
      submitNewComment();
    }
  });

  const commentsToggle = document.getElementById('comments-toggle');
  const commentsBody = document.getElementById('comments-body');
  const commentsChev = document.getElementById('comments-chevron');
  commentsToggle.addEventListener('click', () => {
    if (commentsBody.style.display === 'none') {
      commentsBody.style.display = 'flex';
      commentsChev.style.transform = 'rotate(0deg)';
    } else {
      commentsBody.style.display = 'none';
      commentsChev.style.transform = 'rotate(-90deg)';
    }
  });

  const btnCompVis = document.getElementById('btn-toggle-comp-vis');
  btnCompVis.addEventListener('click', (e) => {
    e.stopPropagation();
    if (selectedMeshes.length === 0) return;
    const curr = selectedMeshes[0].userData.effectiveState || 'opaque';
    const next = getNextState(curr);
    const targets = [...selectedMeshes];
    targets.forEach((m) => { m.userData.compState = next; });

    if (next !== 'opaque') {
      deselectAllComponents();
      targets.forEach((m) => applyMeshState(m, next));
    } else {
      targets.forEach((m) => applyMeshState(m, 'opaque'));
      updateCompStateButton(btnCompVis, 'opaque');
    }
  });

  const layersToggle = document.getElementById('layers-toggle');
  const layersList = document.getElementById('layers-list');
  const chevron = layersToggle.querySelector('.chevron');
  layersToggle.addEventListener('click', () => {
    if (layersList.style.display === 'none') {
      layersList.style.display = 'flex';
      chevron.style.transform = 'rotate(0deg)';
    } else {
      layersList.style.display = 'none';
      chevron.style.transform = 'rotate(-90deg)';
    }
  });

  document.getElementById('btn-reset').addEventListener('click', () => setOrbitView('reset'));
  document.getElementById('btn-top').addEventListener('click', () => setOrbitView('top'));
  document.getElementById('btn-front').addEventListener('click', () => setOrbitView('front'));
  document.getElementById('btn-iso').addEventListener('click', () => setOrbitView('iso'));
}

init();
