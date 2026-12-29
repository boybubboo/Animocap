import { useEffect, useRef, useState } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import { RectAreaLightUniformsLib } from 'three/addons/lights/RectAreaLightUniformsLib.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { FBXLoader } from 'three/addons/loaders/FBXLoader.js';
import * as SkeletonUtils from 'three/addons/utils/SkeletonUtils.js';
import { buildStudioActorRig, createMocapStageFloor } from '../engine/studioRigBuilder';
import { HumanoidRetargetSolver } from '../engine/retargetSolver';
import { detectWebGlCapabilities } from '../engine/gpuDetect';
import { sampleInterpolatedFrame } from '../engine/animationExporter';
import type {
  BoneMapping,
  CameraPreset,
  CanonicalBoneId,
  CompareMode,
  FaceBlendshapes,
  MotionFrame,
  MotionTake,
  RigInfo,
  SolverSettings,
} from '../types/mocap';

export interface Mesh4dInfo {
  name: string;
  duration: number;
  clipCount: number;
}

export interface StageViewportHandle {
  loadRigFile: (file: File | Blob, fileName?: string, assetId?: string) => Promise<void>;
  loadMesh4dFile: (file: File | Blob, fileName?: string) => Promise<void>;
  clearMesh4d: () => void;
  resetToStudioRig: () => void;
  updateBoneMapping: (mapping: BoneMapping) => void;
  recalibrateRestPose: () => void;
  getSolver: () => HumanoidRetargetSolver | null;
  resetAllFilters: () => void;
}

interface StageViewportProps {
  activeTake: MotionTake | null;
  compareTake: MotionTake | null;
  compareMode: CompareMode;
  mesh4dVisible?: boolean;
  mesh4dSideBySide?: boolean;
  isPlaying: boolean;
  isLooping: boolean;
  playbackSpeed: number;
  currentTimeRef: React.MutableRefObject<number>;
  masterVideoRef: React.RefObject<HTMLVideoElement | null>;
  syncToVideo: boolean;
  liveFrameRef: React.MutableRefObject<MotionFrame | null>;
  activeFaceRef: React.MutableRefObject<FaceBlendshapes | null>;
  compareDeltaCmRef: React.MutableRefObject<number | null>;
  isLiveTracking: boolean;
  solverSettings: SolverSettings;
  showSkeleton: boolean;
  xrayMesh: boolean;
  cameraPreset: CameraPreset;
  cameraPresetTrigger: number;
  onTimeUpdate: (timeSec: number) => void;
  onPlaybackEnd: () => void;
  onRigLoaded: (info: RigInfo, mapping: BoneMapping) => void;
  onRigError: (msg: string) => void;
  onMesh4dLoaded?: (info: Mesh4dInfo | null) => void;
  viewportHandleRef: React.MutableRefObject<StageViewportHandle | null>;
}

const CAMERA_PRESETS: Record<CameraPreset, { pos: [number, number, number]; target: [number, number, number] }> = {
  'three-quarter': { pos: [1.85, 1.55, 2.75], target: [0, 0.96, 0] },
  front: { pos: [0, 1.32, 3.15], target: [0, 0.96, 0] },
  side: { pos: [3.15, 1.32, 0.1], target: [0, 0.96, 0] },
  'upper-body': { pos: [0.55, 1.48, 1.55], target: [0, 1.32, 0] },
  face: { pos: [0.15, 1.6, 0.68], target: [0, 1.54, 0.04] },
};

const COMPARE_DELTA_JOINTS: CanonicalBoneId[] = [
  'hips',
  'chest',
  'leftHand',
  'rightHand',
  'leftFoot',
  'rightFoot',
];

function disposeObjectTree(root: THREE.Object3D) {
  root.traverse((obj) => {
    const m = obj as THREE.Mesh;
    if (m.isMesh) {
      m.geometry?.dispose();
      const mats = Array.isArray(m.material) ? m.material : [m.material];
      mats.forEach((mat) => {
        if (!mat) return;
        for (const val of Object.values(mat)) {
          if (val && typeof val === 'object' && 'isTexture' in val && (val as THREE.Texture).isTexture) {
            (val as THREE.Texture).dispose();
          }
        }
        mat.dispose?.();
      });
    }
  });
}

function applyCompareMaterialStyle(root: THREE.Object3D, ghost: boolean) {
  root.traverse((obj) => {
    const mesh = obj as THREE.Mesh;
    if (!mesh.isMesh) return;
    mesh.castShadow = !ghost;
    mesh.receiveShadow = !ghost;
    const mats = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
    for (const mat of mats) {
      if (!mat) continue;
      if (mat.userData.origCompareOpacity === undefined) {
        mat.userData.origCompareOpacity = mat.opacity;
        mat.userData.origCompareTransparent = mat.transparent;
        mat.userData.origCompareDepthWrite = mat.depthWrite;
        if ('color' in mat && (mat as THREE.MeshStandardMaterial).color) {
          mat.userData.origCompareColor = (mat as THREE.MeshStandardMaterial).color.getHex();
        }
        if ('emissive' in mat && (mat as THREE.MeshStandardMaterial).emissive) {
          mat.userData.origCompareEmissive = (mat as THREE.MeshStandardMaterial).emissive.getHex();
          mat.userData.origCompareEmissiveIntensity = (mat as THREE.MeshStandardMaterial).emissiveIntensity;
        }
      }

      if (ghost) {
        mat.transparent = true;
        mat.opacity = 0.42;
        mat.depthWrite = false;
        if ('color' in mat && (mat as THREE.MeshStandardMaterial).color) {
          (mat as THREE.MeshStandardMaterial).color.setHex(0x38bdf8);
        }
        if ('emissive' in mat && (mat as THREE.MeshStandardMaterial).emissive) {
          (mat as THREE.MeshStandardMaterial).emissive.setHex(0x0284c7);
          (mat as THREE.MeshStandardMaterial).emissiveIntensity = 0.65;
        }
      } else {
        mat.transparent = Boolean(mat.userData.origCompareTransparent);
        mat.opacity = typeof mat.userData.origCompareOpacity === 'number' ? mat.userData.origCompareOpacity : 1;
        mat.depthWrite =
          typeof mat.userData.origCompareDepthWrite === 'boolean' ? mat.userData.origCompareDepthWrite : true;
        if (
          typeof mat.userData.origCompareColor === 'number' &&
          'color' in mat &&
          (mat as THREE.MeshStandardMaterial).color
        ) {
          (mat as THREE.MeshStandardMaterial).color.setHex(mat.userData.origCompareColor);
        }
        if (
          typeof mat.userData.origCompareEmissive === 'number' &&
          'emissive' in mat &&
          (mat as THREE.MeshStandardMaterial).emissive
        ) {
          (mat as THREE.MeshStandardMaterial).emissive.setHex(mat.userData.origCompareEmissive);
          (mat as THREE.MeshStandardMaterial).emissiveIntensity =
            typeof mat.userData.origCompareEmissiveIntensity === 'number'
              ? mat.userData.origCompareEmissiveIntensity
              : 0;
        }
      }
      mat.needsUpdate = true;
    }
  });
}

export function StageViewport({
  activeTake,
  compareTake,
  compareMode,
  mesh4dVisible = true,
  mesh4dSideBySide = true,
  isPlaying,
  isLooping,
  playbackSpeed,
  currentTimeRef,
  masterVideoRef,
  syncToVideo,
  liveFrameRef,
  activeFaceRef,
  compareDeltaCmRef,
  isLiveTracking,
  solverSettings,
  showSkeleton,
  xrayMesh,
  cameraPreset,
  cameraPresetTrigger,
  onTimeUpdate,
  onPlaybackEnd,
  onRigLoaded,
  onRigError,
  onMesh4dLoaded,
  viewportHandleRef,
}: StageViewportProps) {
  const mountRef = useRef<HTMLDivElement | null>(null);
  const [contextLost, setContextLost] = useState(false);

  // Sync latest React props into mutable refs so Three.js scene never tears down on UI state changes
  const propsRef = useRef({
    activeTake,
    compareTake,
    compareMode,
    mesh4dVisible,
    mesh4dSideBySide,
    isPlaying,
    isLooping,
    playbackSpeed,
    syncToVideo,
    isLiveTracking,
    solverSettings,
    showSkeleton,
    xrayMesh,
    onTimeUpdate,
    onPlaybackEnd,
    onRigLoaded,
    onRigError,
    onMesh4dLoaded,
  });
  propsRef.current = {
    activeTake,
    compareTake,
    compareMode,
    mesh4dVisible,
    mesh4dSideBySide,
    isPlaying,
    isLooping,
    playbackSpeed,
    syncToVideo,
    isLiveTracking,
    solverSettings,
    showSkeleton,
    xrayMesh,
    onTimeUpdate,
    onPlaybackEnd,
    onRigLoaded,
    onRigError,
    onMesh4dLoaded,
  };

  const cameraGoalRef = useRef<{ pos: THREE.Vector3; target: THREE.Vector3; active: boolean }>({
    pos: new THREE.Vector3(1.85, 1.55, 2.75),
    target: new THREE.Vector3(0, 0.96, 0),
    active: false,
  });

  const skeletonHelperRef = useRef<THREE.SkeletonHelper | null>(null);
  const compareSkeletonHelperRef = useRef<THREE.SkeletonHelper | null>(null);
  const activeRigRootRef = useRef<THREE.Object3D | null>(null);
  const compareRigRootRef = useRef<THREE.Object3D | null>(null);
  const solverRef = useRef<HumanoidRetargetSolver | null>(null);
  const compareSolverRef = useRef<HumanoidRetargetSolver | null>(null);
  const compareHostRef = useRef<THREE.Group | null>(null);
  const rebuildCompareRef = useRef<(() => void) | null>(null);
  const prevCompareModeRef = useRef<CompareMode>('off');

  // Respond to camera preset trigger smoothly
  useEffect(() => {
    if (cameraPresetTrigger === 0) return;
    const preset = CAMERA_PRESETS[cameraPreset];
    cameraGoalRef.current.pos.set(...preset.pos);
    cameraGoalRef.current.target.set(...preset.target);
    cameraGoalRef.current.active = true;
  }, [cameraPreset, cameraPresetTrigger]);

  // Frame both characters nicely when entering Side-by-Side mode
  useEffect(() => {
    const prev = prevCompareModeRef.current;
    prevCompareModeRef.current = compareMode;

    if (compareMode === 'side-by-side' && prev !== 'side-by-side') {
      cameraGoalRef.current.pos.set(0, 1.42, 3.65);
      cameraGoalRef.current.target.set(0, 0.96, 0);
      cameraGoalRef.current.active = true;
    }

    rebuildCompareRef.current?.();
    if (compareRigRootRef.current) {
      applyCompareMaterialStyle(compareRigRootRef.current, compareMode === 'ghost');
    }
    if (compareSolverRef.current) {
      compareSolverRef.current.resetFilters();
    }
  }, [compareMode, compareTake?.id]);

  // Toggle skeleton helper visibility
  useEffect(() => {
    if (skeletonHelperRef.current) {
      skeletonHelperRef.current.visible = showSkeleton;
    }
    if (compareSkeletonHelperRef.current) {
      compareSkeletonHelperRef.current.visible = showSkeleton && compareMode !== 'off' && Boolean(compareTake);
    }
  }, [showSkeleton, compareMode, compareTake]);

  // Toggle mesh X-Ray / translucent inspection mode on primary character
  useEffect(() => {
    const root = activeRigRootRef.current;
    if (!root) return;
    root.traverse((obj) => {
      const mesh = obj as THREE.Mesh;
      if (!mesh.isMesh) return;
      const mats = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
      for (const mat of mats) {
        if (!mat) continue;
        if (mat.userData.origOpacity === undefined) {
          mat.userData.origOpacity = mat.opacity;
          mat.userData.origTransparent = mat.transparent;
        }
        if (xrayMesh) {
          mat.transparent = true;
          mat.opacity = 0.28;
          mat.depthWrite = false;
        } else {
          mat.transparent = Boolean(mat.userData.origTransparent);
          mat.opacity = typeof mat.userData.origOpacity === 'number' ? mat.userData.origOpacity : 1;
          mat.depthWrite = true;
        }
        mat.needsUpdate = true;
      }
    });
  }, [xrayMesh]);

  // Main Three.js WebGL lifecycle (mounts once)
  useEffect(() => {
    const container = mountRef.current;
    if (!container) return;

    const gpu = detectWebGlCapabilities();
    const isSoftwareGl = gpu.isSoftwareGl;

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x0b0d11);
    scene.fog = new THREE.FogExp2(0x0b0d11, 0.085);

    const width = container.clientWidth || window.innerWidth;
    const height = container.clientHeight || window.innerHeight;

    const camera = new THREE.PerspectiveCamera(40, width / height, 0.05, 60);
    camera.position.set(1.85, 1.55, 2.75);

    const renderer = new THREE.WebGLRenderer({
      antialias: !isSoftwareGl,
      powerPreference: 'high-performance',
      preserveDrawingBuffer: false,
    });
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.12;
    renderer.setPixelRatio(isSoftwareGl ? 1 : Math.min(window.devicePixelRatio, 2));
    renderer.setSize(width, height);
    renderer.shadowMap.enabled = !isSoftwareGl;
    renderer.shadowMap.type = THREE.PCFShadowMap;

    container.appendChild(renderer.domElement);

    const onContextLost = (e: Event) => {
      e.preventDefault();
      setContextLost(true);
    };
    const onContextRestored = () => {
      setContextLost(false);
    };
    renderer.domElement.addEventListener('webglcontextlost', onContextLost);
    renderer.domElement.addEventListener('webglcontextrestored', onContextRestored);

    // Mandatory RoomEnvironment PBR reflections
    const pmrem = new THREE.PMREMGenerator(renderer);
    const envTex = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
    scene.environment = envTex;
    pmrem.dispose();

    // Balanced 3-Point Studio Lighting (Warm Key, Cool Fill, Crisp Rim)
    const hemiLight = new THREE.HemisphereLight(0xcbd5e1, 0x161b24, 0.72);
    scene.add(hemiLight);

    const keyLight = new THREE.DirectionalLight(0xfff1dc, 2.35);
    keyLight.position.set(3.2, 5.4, 3.8);
    keyLight.castShadow = !isSoftwareGl;
    keyLight.shadow.mapSize.set(2048, 2048);
    keyLight.shadow.camera.near = 0.5;
    keyLight.shadow.camera.far = 16;
    keyLight.shadow.camera.left = -2.8;
    keyLight.shadow.camera.right = 2.8;
    keyLight.shadow.camera.top = 2.8;
    keyLight.shadow.camera.bottom = -1.2;
    keyLight.shadow.bias = -0.0005;
    keyLight.shadow.normalBias = 0.02;
    scene.add(keyLight);

    const rimLight = new THREE.DirectionalLight(0x93c5fd, 1.35);
    rimLight.position.set(-2.8, 3.2, -3.4);
    scene.add(rimLight);

    if (!isSoftwareGl) {
      RectAreaLightUniformsLib.init();
      const overheadSoftbox = new THREE.RectAreaLight(0xfff8ee, 1.8, 2.4, 1.2);
      overheadSoftbox.position.set(0, 3.8, 1.0);
      overheadSoftbox.lookAt(0, 1.0, 0);
      scene.add(overheadSoftbox);
    }

    // Calibrated mocap stage floor & contact shadows
    const maxAniso = renderer.capabilities.getMaxAnisotropy();
    const stageFloor = createMocapStageFloor(maxAniso);
    scene.add(stageFloor);
    const contactShadow = stageFloor.getObjectByName('ContactShadow') as THREE.Mesh | undefined;

    // Secondary contact shadow for Side-by-Side comparison character
    const compareContactShadow = contactShadow ? contactShadow.clone() : null;
    if (compareContactShadow) {
      compareContactShadow.name = 'CompareContactShadow';
      compareContactShadow.visible = false;
      stageFloor.add(compareContactShadow);
    }

    // Subtle Foot-Pin Contact Rings (only shown when Skeleton Overlay is toggled on!)
    const ringGeo = new THREE.RingGeometry(0.085, 0.106, 28);
    ringGeo.rotateX(-Math.PI / 2);
    const ringMat = new THREE.MeshBasicMaterial({
      color: 0xf59e0b,
      transparent: true,
      opacity: 0.72,
      side: THREE.DoubleSide,
      depthWrite: false,
    });
    const leftFootRing = new THREE.Mesh(ringGeo, ringMat);
    leftFootRing.position.y = 0.006;
    leftFootRing.visible = false;
    scene.add(leftFootRing);

    const rightFootRing = new THREE.Mesh(ringGeo, ringMat);
    rightFootRing.position.y = 0.006;
    rightFootRing.visible = false;
    scene.add(rightFootRing);

    // OrbitControls
    const controls = new OrbitControls(camera, renderer.domElement);
    controls.target.set(0, 0.96, 0);
    controls.enableDamping = !isSoftwareGl;
    controls.dampingFactor = 0.06;
    controls.minDistance = 0.45;
    controls.maxDistance = 9.0;
    controls.maxPolarAngle = Math.PI * 0.495;
    controls.update();

    controls.addEventListener('start', () => {
      cameraGoalRef.current.active = false;
    });

    // Primary & Comparison character host containers
    const characterHost = new THREE.Group();
    characterHost.name = 'CharacterHost';
    scene.add(characterHost);

    const compareHost = new THREE.Group();
    compareHost.name = 'CompareCharacterHost';
    compareHost.visible = false;
    scene.add(compareHost);
    compareHostRef.current = compareHost;

    // ActionMesh v2 4D animated mesh preview host (GLB/GLTF)
    const mesh4dHost = new THREE.Group();
    mesh4dHost.name = 'Mesh4dPreviewHost';
    mesh4dHost.visible = false;
    scene.add(mesh4dHost);
    let mesh4dRoot: THREE.Object3D | null = null;
    let mesh4dMixer: THREE.AnimationMixer | null = null;
    let mesh4dClipDuration = 0;

    const clearMesh4dInternal = () => {
      if (mesh4dMixer) {
        mesh4dMixer.stopAllAction();
        mesh4dMixer = null;
      }
      mesh4dClipDuration = 0;
      if (mesh4dRoot) {
        mesh4dHost.remove(mesh4dRoot);
        disposeObjectTree(mesh4dRoot);
        mesh4dRoot = null;
      }
      mesh4dHost.visible = false;
      propsRef.current.onMesh4dLoaded?.(null);
    };

    // Template metadata so we can rebuild a matching comparison twin whenever Compare Mode turns on
    let currentRigFormat: 'procedural' | 'glb' | 'fbx' = 'procedural';
    let currentRigScale = 1.0;

    const clearCompareCharacter = () => {
      if (compareSkeletonHelperRef.current) {
        scene.remove(compareSkeletonHelperRef.current);
        compareSkeletonHelperRef.current.dispose();
        compareSkeletonHelperRef.current = null;
      }
      if (compareRigRootRef.current) {
        compareHost.remove(compareRigRootRef.current);
        disposeObjectTree(compareRigRootRef.current);
        compareRigRootRef.current = null;
      }
      compareSolverRef.current = null;
      compareHost.visible = false;
      if (compareContactShadow) compareContactShadow.visible = false;
    };

    const ensureCompareCharacter = () => {
      const { compareMode: mode, compareTake: cTake, showSkeleton: skel } = propsRef.current;
      const shouldShow = mode !== 'off' && Boolean(cTake);
      if (!shouldShow) {
        compareHost.visible = false;
        if (compareContactShadow) compareContactShadow.visible = false;
        if (compareSkeletonHelperRef.current) compareSkeletonHelperRef.current.visible = false;
        return;
      }

      if (!compareRigRootRef.current) {
        let twinRoot: THREE.Object3D;
        if (currentRigFormat === 'procedural' || !activeRigRootRef.current) {
          // Cyan-accented Studio Mannequin twin for unmistakable Engine B identity
          twinRoot = buildStudioActorRig(0x22d3ee).root;
        } else {
          // Temporarily reset primary rig to bind pose to take a clean SkeletonUtils clone
          const primarySolver = solverRef.current;
          primarySolver?.resetToRestPose();
          twinRoot = SkeletonUtils.clone(activeRigRootRef.current);
          // Clone materials on twin so Ghost tint never mutates primary character
          twinRoot.traverse((obj) => {
            const mesh = obj as THREE.Mesh;
            if (!mesh.isMesh) return;
            if (Array.isArray(mesh.material)) {
              mesh.material = mesh.material.map((m) => m.clone());
            } else if (mesh.material) {
              mesh.material = mesh.material.clone();
            }
          });
        }

        compareHost.add(twinRoot);
        twinRoot.updateMatrixWorld(true);
        compareRigRootRef.current = twinRoot;

        const twinSolver = new HumanoidRetargetSolver(twinRoot, solverRef.current?.mapping);
        twinSolver.rootScale = currentRigScale;
        compareSolverRef.current = twinSolver;

        if (twinSolver.allBones.length > 0) {
          const helper = new THREE.SkeletonHelper(twinRoot);
          const mat = helper.material as THREE.LineBasicMaterial;
          mat.color.setHex(0x22d3ee);
          mat.depthTest = false;
          helper.renderOrder = 998;
          helper.visible = skel;
          scene.add(helper);
          compareSkeletonHelperRef.current = helper;
        }
      }

      applyCompareMaterialStyle(compareRigRootRef.current, mode === 'ghost');
      compareHost.visible = true;
      if (compareSkeletonHelperRef.current) {
        compareSkeletonHelperRef.current.visible = skel;
      }
    };

    rebuildCompareRef.current = ensureCompareCharacter;

    const clearCurrentCharacter = () => {
      clearCompareCharacter();
      if (skeletonHelperRef.current) {
        scene.remove(skeletonHelperRef.current);
        skeletonHelperRef.current.dispose();
        skeletonHelperRef.current = null;
      }
      if (activeRigRootRef.current) {
        characterHost.remove(activeRigRootRef.current);
        disposeObjectTree(activeRigRootRef.current);
        activeRigRootRef.current = null;
      }
      solverRef.current = null;
    };

    const mountCharacter = (
      modelRoot: THREE.Object3D,
      id: string,
      name: string,
      format: 'procedural' | 'glb' | 'fbx'
    ) => {
      clearCurrentCharacter();
      currentRigFormat = format;

      // Enable shadows & calibrate environment intensity
      modelRoot.traverse((obj) => {
        const mesh = obj as THREE.Mesh;
        if (mesh.isMesh) {
          mesh.castShadow = true;
          mesh.receiveShadow = true;
          const mats = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
          for (const mat of mats) {
            if (mat && 'envMapIntensity' in mat) {
              (mat as THREE.MeshStandardMaterial).envMapIntensity = 0.85;
            }
          }
        }
      });

      // Normalize scale to ~1.74m tall and ground bottom flush on y = 0
      modelRoot.updateMatrixWorld(true);
      const box = new THREE.Box3().setFromObject(modelRoot);
      const size = new THREE.Vector3();
      const center = new THREE.Vector3();
      box.getSize(size);
      box.getCenter(center);

      let appliedScale = 1.0;
      if (format !== 'procedural' && size.y > 0.001) {
        appliedScale = 1.74 / size.y;
        modelRoot.scale.multiplyScalar(appliedScale);
        modelRoot.updateMatrixWorld(true);

        const scaledBox = new THREE.Box3().setFromObject(modelRoot);
        const scaledCenter = new THREE.Vector3();
        scaledBox.getCenter(scaledCenter);
        modelRoot.position.x -= scaledCenter.x;
        modelRoot.position.z -= scaledCenter.z;
        modelRoot.position.y -= scaledBox.min.y;
      }
      currentRigScale = appliedScale;

      characterHost.add(modelRoot);
      modelRoot.updateMatrixWorld(true);
      activeRigRootRef.current = modelRoot;

      const solver = new HumanoidRetargetSolver(modelRoot);
      solver.rootScale = appliedScale;
      if (format !== 'procedural' && solver.isBindFacingBackwards()) {
        modelRoot.rotation.y += Math.PI;
        modelRoot.updateMatrixWorld(true);
        const rotBox = new THREE.Box3().setFromObject(modelRoot);
        const rotCenter = new THREE.Vector3();
        rotBox.getCenter(rotCenter);
        modelRoot.position.x -= rotCenter.x;
        modelRoot.position.z -= rotCenter.z;
        modelRoot.position.y -= rotBox.min.y;
        modelRoot.updateMatrixWorld(true);
        solver.facingCorrected180 = true;
        solver.calibrateRestPose();
      }
      solverRef.current = solver;

      // Skeleton visualization helper
      if (solver.allBones.length > 0) {
        const helper = new THREE.SkeletonHelper(modelRoot);
        const mat = helper.material as THREE.LineBasicMaterial;
        mat.color.setHex(0xf59e0b);
        mat.depthTest = false;
        helper.renderOrder = 999;
        helper.visible = propsRef.current.showSkeleton;
        scene.add(helper);
        skeletonHelperRef.current = helper;
      }

      // Apply current X-Ray state if active
      if (propsRef.current.xrayMesh) {
        modelRoot.traverse((obj) => {
          const mesh = obj as THREE.Mesh;
          if (!mesh.isMesh) return;
          const mats = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
          for (const mat of mats) {
            if (!mat) continue;
            mat.userData.origOpacity = mat.opacity;
            mat.userData.origTransparent = mat.transparent;
            mat.transparent = true;
            mat.opacity = 0.28;
            mat.depthWrite = false;
            mat.needsUpdate = true;
          }
        });
      }

      // If Compare Mode is already active, immediately spawn the matching comparison twin
      ensureCompareCharacter();

      const info = solver.getRigInfo(id, name, format);
      propsRef.current.onRigLoaded(info, { ...solver.mapping });
    };

    const loadDefaultStudioRig = () => {
      const { root } = buildStudioActorRig(0xd98218);
      mountCharacter(root, 'studio-actor-rig', 'Studio Mannequin Rig', 'procedural');
    };

    loadDefaultStudioRig();

    // Pre-warm shaders once on hardware GPUs
    if (!isSoftwareGl) {
      renderer.compile(scene, camera);
    }

    // Expose imperative handle to App
    const gltfLoader = new GLTFLoader();
    const fbxLoader = new FBXLoader();

    viewportHandleRef.current = {
      loadRigFile: async (file: File | Blob, fileName?: string, assetId?: string) => {
        const resolvedName = fileName || (file instanceof File ? file.name : 'character.glb');
        const resolvedId = assetId || `rig-${Date.now()}`;
        const ext = resolvedName.split('.').pop()?.toLowerCase() || '';
        const buffer = await file.arrayBuffer();

        if (ext === 'glb' || ext === 'gltf') {
          await new Promise<void>((resolve, reject) => {
            gltfLoader.parse(
              buffer,
              '',
              (gltf) => {
                mountCharacter(gltf.scene, resolvedId, resolvedName, 'glb');
                resolve();
              },
              (err) => reject(err)
            );
          });
        } else if (ext === 'fbx') {
          try {
            const fbxGroup = fbxLoader.parse(buffer, '');
            mountCharacter(fbxGroup, resolvedId, resolvedName, 'fbx');
          } catch (err) {
            propsRef.current.onRigError(
              err instanceof Error ? `FBX parse error: ${err.message}` : 'Failed to parse FBX rig'
            );
            throw err;
          }
        } else {
          const errMsg = 'Unsupported file format. Please upload a rigged .glb, .gltf, or .fbx file.';
          propsRef.current.onRigError(errMsg);
          throw new Error(errMsg);
        }
      },
      loadMesh4dFile: async (file: File | Blob, fileName?: string) => {
        const resolvedName = fileName || (file instanceof File ? file.name : 'actionmesh_4d.glb');
        const ext = resolvedName.split('.').pop()?.toLowerCase() || '';
        if (ext !== 'glb' && ext !== 'gltf') {
          const errMsg = '4D Mesh preview supports .glb or .gltf files exported by ActionMesh v2.';
          propsRef.current.onRigError(errMsg);
          throw new Error(errMsg);
        }
        const buffer = await file.arrayBuffer();
        await new Promise<void>((resolve, reject) => {
          gltfLoader.parse(
            buffer,
            '',
            (gltf) => {
              clearMesh4dInternal();
              const root = gltf.scene;
              root.traverse((obj) => {
                const m = obj as THREE.Mesh;
                if (m.isMesh) {
                  m.castShadow = !isSoftwareGl;
                  m.receiveShadow = !isSoftwareGl;
                }
              });

              // Normalize height to ~1.72m and place base cleanly on floor y=0
              const box = new THREE.Box3().setFromObject(root);
              const size = new THREE.Vector3();
              const center = new THREE.Vector3();
              box.getSize(size);
              box.getCenter(center);
              const scale = size.y > 0.001 ? 1.72 / size.y : 1;
              root.scale.setScalar(scale);
              root.position.set(-center.x * scale, -box.min.y * scale, -center.z * scale);

              mesh4dHost.add(root);
              mesh4dRoot = root;

              let clipDuration = 0;
              if (gltf.animations && gltf.animations.length > 0) {
                const mixer = new THREE.AnimationMixer(root);
                gltf.animations.forEach((clip) => {
                  const action = mixer.clipAction(clip);
                  action.play();
                  clipDuration = Math.max(clipDuration, clip.duration);
                });
                mixer.setTime(0);
                mesh4dMixer = mixer;
                mesh4dClipDuration = clipDuration;
              }

              mesh4dHost.visible = Boolean(propsRef.current.mesh4dVisible ?? true);
              propsRef.current.onMesh4dLoaded?.({
                name: resolvedName,
                duration: clipDuration,
                clipCount: gltf.animations?.length ?? 0,
              });
              resolve();
            },
            (err) => reject(err)
          );
        });
      },
      clearMesh4d: () => {
        clearMesh4dInternal();
      },
      resetToStudioRig: () => {
        loadDefaultStudioRig();
      },
      updateBoneMapping: (mapping: BoneMapping) => {
        if (!solverRef.current) return;
        solverRef.current.updateMapping(mapping);
        compareSolverRef.current?.updateMapping(mapping);
        const solver = solverRef.current;
        const info = solver.getRigInfo(
          'active',
          activeRigRootRef.current?.name || 'Custom Character',
          activeRigRootRef.current?.name === 'StudioActor_ActionRig' ? 'procedural' : 'glb'
        );
        propsRef.current.onRigLoaded(info, { ...solver.mapping });
      },
      recalibrateRestPose: () => {
        if (solverRef.current) {
          solverRef.current.resetToRestPose();
          solverRef.current.calibrateRestPose();
        }
        if (compareSolverRef.current) {
          compareSolverRef.current.resetToRestPose();
          compareSolverRef.current.calibrateRestPose();
        }
      },
      getSolver: () => solverRef.current,
      resetAllFilters: () => {
        solverRef.current?.resetFilters();
        compareSolverRef.current?.resetFilters();
      },
    };

    // Resize listener
    const handleResize = () => {
      if (!container) return;
      const w = container.clientWidth || window.innerWidth;
      const h = container.clientHeight || window.innerHeight;
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
    };
    window.addEventListener('resize', handleResize);

    // Animation loop with software-WebGL afterDraw pacing (Zero-GC scratch vectors)
    let frameId = 0;
    let disposed = false;
    let lastNow = performance.now();
    let lastUiSync = 0;
    const hipsWorldPos = new THREE.Vector3();
    const compareHipsWorldPos = new THREE.Vector3();
    const deltaA = new THREE.Vector3();
    const deltaB = new THREE.Vector3();

    const afterDraw = (cb: () => void) => {
      const gl = renderer.getContext() as WebGL2RenderingContext;
      if (!gl || typeof gl.fenceSync !== 'function') {
        frameId = window.setTimeout(cb, 80);
        return;
      }
      const sync = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0);
      gl.flush();
      const poll = () => {
        if (disposed) {
          if (sync) gl.deleteSync(sync);
          return;
        }
        const state = sync && gl.getSyncParameter(sync, gl.SYNC_STATUS);
        if (state === gl.UNSIGNALED) {
          frameId = window.setTimeout(poll, 5);
        } else {
          if (sync) gl.deleteSync(sync);
          frameId = window.setTimeout(cb, 80);
        }
      };
      frameId = window.setTimeout(poll, 5);
    };

    const tick = () => {
      if (disposed) return;

      const now = performance.now();
      const dt = Math.min(0.05, Math.max(0.001, (now - lastNow) / 1000));
      lastNow = now;

      const {
        activeTake: take,
        compareTake: cTake,
        compareMode: cMode,
        isPlaying: playing,
        isLooping: looping,
        playbackSpeed: speed,
        syncToVideo: useVideoClock,
        isLiveTracking: live,
        solverSettings: settings,
        showSkeleton: skelVisible,
      } = propsRef.current;

      // Smooth damped camera preset transitions
      if (cameraGoalRef.current.active) {
        const lambda = 7.5;
        camera.position.x = THREE.MathUtils.damp(camera.position.x, cameraGoalRef.current.pos.x, lambda, dt);
        camera.position.y = THREE.MathUtils.damp(camera.position.y, cameraGoalRef.current.pos.y, lambda, dt);
        camera.position.z = THREE.MathUtils.damp(camera.position.z, cameraGoalRef.current.pos.z, lambda, dt);
        controls.target.x = THREE.MathUtils.damp(controls.target.x, cameraGoalRef.current.target.x, lambda, dt);
        controls.target.y = THREE.MathUtils.damp(controls.target.y, cameraGoalRef.current.target.y, lambda, dt);
        controls.target.z = THREE.MathUtils.damp(controls.target.z, cameraGoalRef.current.target.z, lambda, dt);

        if (
          camera.position.distanceToSquared(cameraGoalRef.current.pos) < 0.0004 &&
          controls.target.distanceToSquared(cameraGoalRef.current.target) < 0.0004
        ) {
          cameraGoalRef.current.active = false;
        }
      }

      controls.update();

      // Smooth host X separation for Side-by-Side Engine Compare OR 4D Mesh Preview
      const show4d = Boolean(mesh4dRoot && propsRef.current.mesh4dVisible);
      const side4d = show4d && Boolean(propsRef.current.mesh4dSideBySide);
      mesh4dHost.visible = show4d;
      const isCompareActive = cMode !== 'off' && Boolean(cTake) && !live && !side4d;
      const targetPrimaryX = side4d ? -0.78 : isCompareActive && cMode === 'side-by-side' ? -0.68 : 0;
      const targetCompareX = isCompareActive && cMode === 'side-by-side' ? 0.68 : 0;
      const target4dX = side4d ? 0.78 : 0;
      characterHost.position.x = THREE.MathUtils.damp(characterHost.position.x, targetPrimaryX, 10, dt);
      compareHost.position.x = THREE.MathUtils.damp(compareHost.position.x, targetCompareX, 10, dt);
      mesh4dHost.position.x = THREE.MathUtils.damp(mesh4dHost.position.x, target4dX, 10, dt);

      // Sync ActionMesh v2 4D mesh animation mixer deterministically with timeline clock
      if (show4d && mesh4dMixer && mesh4dClipDuration > 0.001) {
        const rawT = Math.max(0, currentTimeRef.current);
        const mTime = looping ? rawT % mesh4dClipDuration : Math.min(rawT, mesh4dClipDuration);
        mesh4dMixer.setTime(mTime);
      }

      // Apply live webcam pose OR playback take pose onto primary (& optional compare) skeleton
      const solver = solverRef.current;
      const compareSolver = compareSolverRef.current;

      if (solver) {
        if (settings.previewRestPose) {
          solver.applyPreviewRestPose(settings);
          if (isCompareActive && compareSolver) {
            compareSolver.applyPreviewRestPose(settings);
          }
          compareDeltaCmRef.current = null;
        } else if (live && liveFrameRef.current) {
          const liveFrame = liveFrameRef.current;
          const liveFace = settings.captureFace ? liveFrame.faceBlendshapes ?? undefined : undefined;
          solver.applyPoseFrame(
            {
              worldLandmarks: liveFrame.worldLandmarks,
              landmarks: liveFrame.landmarks,
              headRotation: liveFrame.headRotation,
              faceBlendshapes: liveFace,
            },
            dt,
            settings
          );
          activeFaceRef.current = liveFace ?? null;
          compareDeltaCmRef.current = null;
        } else if (take && take.frames.length > 0) {
          if (playing) {
            const vid = useVideoClock ? masterVideoRef.current : null;
            if (vid && vid.readyState >= 2 && !vid.paused && !vid.seeking && Number.isFinite(vid.currentTime)) {
              const prevT = currentTimeRef.current;
              const nextT = Math.min(take.duration, Math.max(0, vid.currentTime));
              if (Math.abs(prevT - nextT) > 0.35) {
                solver.resetFilters();
                compareSolver?.resetFilters();
              }
              currentTimeRef.current = nextT;
            } else if (!useVideoClock || !vid) {
              let nextT = currentTimeRef.current + dt * speed;
              if (nextT >= take.duration) {
                if (looping) {
                  nextT = nextT % Math.max(0.05, take.duration);
                  solver.resetFilters();
                  compareSolver?.resetFilters();
                } else {
                  nextT = take.duration;
                  propsRef.current.onPlaybackEnd();
                }
              }
              currentTimeRef.current = nextT;
            }
            if (now - lastUiSync > 33) {
              lastUiSync = now;
              propsRef.current.onTimeUpdate(currentTimeRef.current);
            }
          }

          const sampledFrame = sampleInterpolatedFrame(take, currentTimeRef.current);
          solver.applyPoseFrame(sampledFrame, dt, settings, take.referenceScreenHip);

          let faceForMonitor = sampledFrame.faceBlendshapes ?? null;

          // Frame-locked Compare character update
          if (isCompareActive && compareSolver && cTake && cTake.frames.length > 0) {
            const cTime = Math.min(cTake.duration, currentTimeRef.current);
            const cSample = sampleInterpolatedFrame(cTake, cTime);
            compareSolver.applyPoseFrame(cSample, dt, settings, cTake.referenceScreenHip);
            if (!faceForMonitor && cSample.faceBlendshapes) {
              faceForMonitor = cSample.faceBlendshapes;
            }

            // Compute live joint divergence (cm) between Engine A and Engine B (removing side-by-side X offset)
            let distSum = 0;
            let distCount = 0;
            const sepX = compareHost.position.x - characterHost.position.x;
            for (let i = 0; i < COMPARE_DELTA_JOINTS.length; i++) {
              const id = COMPARE_DELTA_JOINTS[i];
              const calA = solver.calibrated[id];
              const calB = compareSolver.calibrated[id];
              if (calA && calB) {
                calA.bone.getWorldPosition(deltaA);
                calB.bone.getWorldPosition(deltaB);
                deltaB.x -= sepX;
                distSum += deltaA.distanceTo(deltaB);
                distCount++;
              }
            }
            compareDeltaCmRef.current = distCount > 0 ? (distSum / distCount) * 100 : null;
          } else {
            compareDeltaCmRef.current = null;
          }

          activeFaceRef.current = faceForMonitor;
        }

        // Keep primary contact shadow centered under character hips
        if (contactShadow && solver.calibrated.hips) {
          solver.calibrated.hips.bone.getWorldPosition(hipsWorldPos);
          contactShadow.position.x = hipsWorldPos.x;
          contactShadow.position.z = hipsWorldPos.z;
        }

        // Keep compare contact shadow centered under Engine B in Side-by-Side mode
        if (compareContactShadow) {
          if (isCompareActive && cMode === 'side-by-side' && compareSolver?.calibrated.hips) {
            compareSolver.calibrated.hips.bone.getWorldPosition(compareHipsWorldPos);
            compareContactShadow.position.x = compareHipsWorldPos.x;
            compareContactShadow.position.z = compareHipsWorldPos.z;
            compareContactShadow.visible = true;
          } else {
            compareContactShadow.visible = false;
          }
        }

        // Subtle Foot Pin IK floor contact rings (only shown when Skeleton Overlay is enabled)
        if (skelVisible && settings.footLock) {
          const pin = solver.getFootPinStatus();
          leftFootRing.visible = pin.leftLocked;
          if (pin.leftLocked) {
            leftFootRing.position.set(pin.leftAnchor.x, 0.006, pin.leftAnchor.z);
          }
          rightFootRing.visible = pin.rightLocked;
          if (pin.rightLocked) {
            rightFootRing.position.set(pin.rightAnchor.x, 0.006, pin.rightAnchor.z);
          }
        } else {
          leftFootRing.visible = false;
          rightFootRing.visible = false;
        }
      }

      renderer.render(scene, camera);

      if (isSoftwareGl) {
        afterDraw(tick);
      } else {
        frameId = requestAnimationFrame(tick);
      }
    };

    tick();

    return () => {
      disposed = true;
      cancelAnimationFrame(frameId);
      window.clearTimeout(frameId);
      window.removeEventListener('resize', handleResize);
      renderer.domElement.removeEventListener('webglcontextlost', onContextLost);
      renderer.domElement.removeEventListener('webglcontextrestored', onContextRestored);
      clearCurrentCharacter();
      ringGeo.dispose();
      ringMat.dispose();
      controls.dispose();
      envTex.dispose();
      renderer.dispose();
      if (renderer.domElement.parentNode === container) {
        container.removeChild(renderer.domElement);
      }
      viewportHandleRef.current = null;
      rebuildCompareRef.current = null;
    };
  }, [
    activeFaceRef,
    compareDeltaCmRef,
    currentTimeRef,
    liveFrameRef,
    masterVideoRef,
    viewportHandleRef,
  ]);

  return (
    <div className="relative w-full h-full overflow-hidden bg-[#0b0d11]">
      <div ref={mountRef} className="w-full h-full" />
      {contextLost && (
        <div className="absolute inset-0 z-30 flex flex-col items-center justify-center bg-[#0b0d11] text-center px-6">
          <p className="font-display text-lg font-semibold text-slate-100">WebGL Context Interrupted</p>
          <p className="mt-2 max-w-md text-sm text-slate-400">
            The GPU driver reset the 3D viewport. Waiting for automatic restoration, or reload the page to reinitialize.
          </p>
        </div>
      )}
    </div>
  );
}
