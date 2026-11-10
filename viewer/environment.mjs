import * as THREE from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { Sky } from "three/addons/objects/Sky.js";

// Kenney Nature Kit 2.1, CC0. Original license: environment-assets/kenney/License.txt.
// https://kenney.nl/assets/nature-kit — these skins do not add objects or extend the scene DSL.
const TREE_ASSETS = {
  round: new URL("./environment-assets/kenney/tree_default.glb", import.meta.url),
  pine: new URL("./environment-assets/kenney/tree_pineDefaultA.glb", import.meta.url),
};

/** Set up a visual environment and preload skins before the caller enables live input. */
export async function loadEnvironment({ renderer, scene, ground, sun }) {
  renderer.setPixelRatio(Math.min(globalThis.devicePixelRatio ?? 1, 2));
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 0.85;
  scene.background = new THREE.Color(0x9cc7e8);
  scene.fog = new THREE.Fog(0xb9d5ea, 40, 110);

  const sky = new Sky();
  sky.name = "environment-sky";
  sky.scale.setScalar(1000);
  const direction = new THREE.Vector3().setFromSphericalCoords(
    1, THREE.MathUtils.degToRad(55), THREE.MathUtils.degToRad(25),
  );
  sky.material.uniforms.sunPosition.value.copy(direction);
  sky.material.uniforms.turbidity.value = 6;
  sky.material.uniforms.rayleigh.value = 1.5;
  // Environment objects belong directly to scene, outside the predicted world group.
  scene.add(sky);

  const hemisphere = scene.children.find((object) => object.isHemisphereLight)
    ?? new THREE.HemisphereLight();
  hemisphere.color.set(0xcfe6ff);
  hemisphere.groundColor.set(0x5a7a3a);
  hemisphere.intensity = 1.1;
  if (!hemisphere.parent) scene.add(hemisphere);

  sun.color.set(0xfff1d6);
  sun.intensity = 2.6;
  sun.position.copy(direction).multiplyScalar(60);
  sun.castShadow = true;
  sun.shadow.mapSize.set(2048, 2048);
  Object.assign(sun.shadow.camera, { left: -40, right: 40, top: 40, bottom: -40, far: 200 });
  sun.shadow.camera.updateProjectionMatrix();
  sun.shadow.bias = -0.0005;

  ground.material.color.set(0x6fa34a);
  ground.material.roughness = 1;
  ground.receiveShadow = true;

  const loader = new GLTFLoader();
  const sources = new Map();
  await Promise.all(Object.entries(TREE_ASSETS).map(async ([kind, url]) => {
    try {
      const { scene: object } = await loader.loadAsync(url.href);
      const box = new THREE.Box3().setFromObject(object);
      const size = box.getSize(new THREE.Vector3());
      if (![size.x, size.y, size.z].every((value) => Number.isFinite(value) && value > 0)) {
        throw new Error("Tree asset has invalid bounds");
      }
      sources.set(kind, { object, size, center: box.getCenter(new THREE.Vector3()), url: url.href });
    } catch (error) {
      console.warn(`Cannot load ${kind} tree skin; keeping the procedural tree.`, error);
    }
  }));

  return {
    /** Build synchronously; the caller applies scale, centre and rotation to its own parent once. */
    buildTree(item, materialFactory) {
      if (item.brick !== "tree") return null;
      const source = sources.get(item.p.kind === "pine" ? "pine" : "round");
      const height = item.p.h;
      if (!source || !Number.isFinite(height) || height < 0) return null;

      const object = source.object.clone(true);
      object.position.sub(source.center);
      object.traverse((part) => {
        if (!part.isMesh) return;
        // Make fresh materials for every mesh/instance. The factory carries finish,
        // ghost transparency, revision flash and commit state from the drawable.
        const hasVertexColors = part.geometry.hasAttribute("color");
        const explicitColor = item.p.color != null;
        const makeMaterial = (original) => {
          const color = explicitColor ? item.p.color : hasVertexColors ? "#ffffff"
            : original.color ? `#${original.color.getHexString()}` : undefined;
          const material = materialFactory(color);
          // Keep the source palette until a DSL color explicitly replaces it.
          material.vertexColors = hasVertexColors && !explicitColor;
          return material;
        };
        part.material = Array.isArray(part.material)
          ? part.material.map(makeMaterial) : makeMaterial(part.material);
        part.castShadow = part.receiveShadow = true;
      });

      const tree = new THREE.Group();
      tree.name = "tree-skin";
      tree.userData.asset = { source: source.url, license: "CC0", creator: "Kenney" };
      tree.add(object);
      // Match interpreter.baseSize exactly, before the caller applies p.scale:
      // [0.5 * h, h, 0.5 * h], with the bounding-box centre at the local origin.
      tree.scale.set(height * 0.5 / source.size.x, height / source.size.y,
        height * 0.5 / source.size.z);
      return tree;
    },
  };
}
