// Shared "look real" pass: filmic tone mapping, image-based lighting, soft shadows,
// calmer colours and a light film grain. Each page keeps its own scene and design.
import * as THREE from 'three';
import { RoomEnvironment } from './RoomEnvironment.js';

export function realism(renderer, scene, key, o = {}) {
  if (!renderer) return () => {};
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = o.exposure ?? 1.0;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  const pm = new THREE.PMREMGenerator(renderer);
  scene.environment = pm.fromScene(new RoomEnvironment(), 0.04).texture;
  scene.environmentIntensity = o.env ?? 0.45;
  if (key) {
    key.castShadow = true;
    key.shadow.mapSize.set(2048, 2048);
    const s = o.shadowSize ?? 20, c = key.shadow.camera;
    c.left = -s; c.right = s; c.top = s; c.bottom = -s; c.near = 0.5; c.far = o.shadowFar ?? 80;
    key.shadow.bias = -0.0004; key.shadow.normalBias = 0.02; key.shadow.radius = 4;
  }
  const desat = o.desat ?? 0.18, seen = new WeakSet(), hsl = {};
  function tidy(m) {
    if (!m || seen.has(m)) return; seen.add(m);
    if (m.isMeshStandardMaterial) {
      if (m.color && desat) { m.color.getHSL(hsl); m.color.setHSL(hsl.h, hsl.s * (1 - desat), hsl.l); }
      if (m.emissive && m.emissiveIntensity) m.emissiveIntensity *= o.emissive ?? 0.6;
      if (m.roughness < 0.25 && !m.transparent) m.roughness = 0.25;
    }
  }
  function sweep() {
    scene.traverse(ob => {
      if (!ob.isMesh && !ob.isInstancedMesh) return;
      const mats = Array.isArray(ob.material) ? ob.material : [ob.material];
      const solid = mats.some(m => m.isMeshStandardMaterial && !m.transparent);
      if (ob.userData.noShadow) return;
      if (solid) { ob.castShadow = true; ob.receiveShadow = true; }
      else if (mats.some(m => m.isMeshStandardMaterial)) ob.receiveShadow = true;
      mats.forEach(tidy);
    });
  }
  sweep();
  // scenes add meshes after load, so sweep again for a while
  let n = 0; const t = setInterval(() => { sweep(); if (++n > 12) clearInterval(t); }, 500);
  if (o.grain !== false) grain(renderer.domElement, o.grainOpacity ?? 0.07);
  return sweep;
}

function grain(cv, op) {
  const host = cv.parentElement, fixed = getComputedStyle(cv).position === 'fixed';
  if (!host || host.querySelector(':scope > .rl-grain')) return;
  const c = document.createElement('canvas'); c.width = c.height = 160;
  const x = c.getContext('2d'), d = x.createImageData(160, 160);
  for (let i = 0; i < d.data.length; i += 4) { const v = Math.random() * 255 | 0; d.data[i] = d.data[i + 1] = d.data[i + 2] = v; d.data[i + 3] = 255; }
  x.putImageData(d, 0, 0);
  const g = document.createElement('div'); g.className = 'rl-grain'; g.setAttribute('aria-hidden', 'true');
  g.style.cssText = `position:${fixed ? 'fixed' : 'absolute'};inset:0;pointer-events:none;z-index:1;opacity:${op};mix-blend-mode:overlay;background:url(${c.toDataURL()});` +
    'box-shadow:inset 0 0 180px rgba(0,0,0,.35)';
  if (!fixed && getComputedStyle(host).position === 'static') host.style.position = 'relative';
  host.appendChild(g);
}
