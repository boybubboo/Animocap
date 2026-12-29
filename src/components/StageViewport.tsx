import { useEffect, useRef, useState } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import { RectAreaLightUniformsLib } from 'three/addons/lights/RectAreaLightUniformsLib.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { FBXLoader } from 'three/addons/loaders/FBXLoader.js';
import { buildStudioActorRig, createMocapStageFloor } from '../engine/studioRigBuilder';
import { HumanoidRetargetSolver } from '../engine/retargetSolver';
import { detectWebGlCapabilities } from '../engine/gpuDetect';
import { sampleInterpolatedFrame } from '../engine/animationExporter';
import type {
  BoneMapping,
  CameraPreset,
  MotionTake,
  PoseLandmark3D,
  RigInfo,
  SolverSettings,
} from '../types/mocap';

export interface StageViewportHandle {
  loadRigFile: (file: File | Blob, fileName?: string, assetId?: string) => Promise<void>;
  resetToStudioRig: () => void;
  updateBoneMapping: (mapping: BoneMapping) => void;
  recalibrateRestPose: () => void;
  getSolver: () => HumanoidRetargetSolver | null;
}

interface StageViewportProps {
  activeTake: MotionTake | null;
  isPlaying: boolean;
  isLooping: boolean;
  playbackSpeed: number;
  currentTimeRef: React.MutableRefObject<number>;
  masterVideoRef: React.RefObject<HTMLVideoElement | null>;
  syncToVideo: boolean;
  liveLandmarksRef: React.MutableRefObject<PoseLandmark3D[] | null>;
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
  viewportHandleRef: React.MutableRefObject<StageViewportHandle | null>;
}

const CAMERA_PRESETS: Record<CameraPreset, { pos: [number, number, number]; target: [number, number, number] }> = {
  'three-quarter': { pos: [1.85, 1.55, 2.75], target: [0, 0.96, 0] },
  front: { pos: [0, 1.32, 3.15], target: [0, 0.96, 0] },
  side: { pos: [3.15, 1.32, 0.1], target: [0, 0.96, 0] },
  'upper-body': { pos: [0.55, 1.48, 1.55], target: [0, 1.32, 0] },
};

export function StageViewport({
  activeTake,
  isPlaying,
  isLooping,
  playbackSpeed,
  currentTimeRef,
  masterVideoRef,
  syncToVideo,
  liveLandmarksRef,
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
  viewportHandleRef,
}: StageViewportProps) {
  const mountRef = useRef<HTMLDivElement | null>(null);
  const [contextLost, setContextLost] = useState(false);

  // Sync latest React props into mutable refs so Three.js scene never tears down on UI state changes
  const propsRef = useRef({
    activeTake,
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
  });
  propsRef.current = {
    activeTake,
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
  };

  const cameraGoalRef = useRef<{ pos: THREE.Vector3; target: THREE.Vector3; active: boolean }>({
    pos: new THREE.Vector3(1.85, 1.55, 2.75),
    target: new THREE.Vector3(0, 0.96, 0),
    active: false,
  });

  const skeletonHelperRef = useRef<THREE.SkeletonHelper | null>(null);
  const activeRigRootRef = useRef<THREE.Object3D | null>(null);
  const solverRef = useRef<HumanoidRetargetSolver | null>(null);

  // Respond to camera preset trigger smoothly
  useEffect(() => {
    if (cameraPresetTrigger === 0) return;
    const preset = CAMERA_PRESETS[cameraPreset];
    cameraGoalRef.current.pos.set(...preset.pos);
    cameraGoalRef.current.target.set(...preset.target);
    cameraGoalRef.current.active = true;
  }, [cameraPreset, cameraPresetTrigger]);

  // Toggle skeleton helper visibility
  useEffect(() => {
    if (skeletonHelperRef.current) {
      skeletonHelperRef.current.visible = showSkeleton;
    }
  }, [showSkeleton]);

  // Toggle mesh X-Ray / translucent inspection mode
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
    renderer.shadowMap.type = THREE.PCFSoftShadowMap;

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
    keyLight.shadow.camera.left = -2.4;
    keyLight.shadow.camera.right = 2.4;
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

    // Calibrated mocap stage floor & contact shadow
    const maxAniso = renderer.capabilities.getMaxAnisotropy();
    const stageFloor = createMocapStageFloor(maxAniso);
    scene.add(stageFloor);
    const contactShadow = stageFloor.getObjectByName('ContactShadow');

    // OrbitControls
    const controls = new OrbitControls(camera, renderer.domElement);
    controls.target.set(0, 0.96, 0);
    controls.enableDamping = !isSoftwareGl;
    controls.dampingFactor = 0.06;
    controls.minDistance = 0.8;
    controls.maxDistance = 9.0;
    controls.maxPolarAngle = Math.PI * 0.495;
    controls.update();

    controls.addEventListener('start', () => {
      cameraGoalRef.current.active = false;
    });

    // Character host container
    const characterHost = new THREE.Group();
    characterHost.name = 'CharacterHost';
    scene.add(characterHost);

    const clearCurrentCharacter = () => {
      if (skeletonHelperRef.current) {
        scene.remove(skeletonHelperRef.current);
        skeletonHelperRef.current.dispose();
        skeletonHelperRef.current = null;
      }
      if (activeRigRootRef.current) {
        characterHost.remove(activeRigRootRef.current);
        activeRigRootRef.current.traverse((obj) => {
          const m = obj as THREE.Mesh;
          if (m.isMesh) {
            m.geometry?.dispose();
            const mats = Array.isArray(m.material) ? m.material : [m.material];
            mats.forEach((mat) => {
              if (!mat) return;
              // Explicitly release GPU texture memory from uploaded GLB/FBX materials
              for (const val of Object.values(mat)) {
                if (val && typeof val === 'object' && 'isTexture' in val && (val as THREE.Texture).isTexture) {
                  (val as THREE.Texture).dispose();
                }
              }
              mat.dispose?.();
            });
          }
        });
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

      characterHost.add(modelRoot);
      modelRoot.updateMatrixWorld(true);
      activeRigRootRef.current = modelRoot;

      const solver = new HumanoidRetargetSolver(modelRoot);
      solver.rootScale = appliedScale;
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

      const info = solver.getRigInfo(id, name, format);
      propsRef.current.onRigLoaded(info, { ...solver.mapping });
    };

    const loadDefaultStudioRig = () => {
      const { root } = buildStudioActorRig();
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
      resetToStudioRig: () => {
        loadDefaultStudioRig();
      },
      updateBoneMapping: (mapping: BoneMapping) => {
        if (!solverRef.current) return;
        solverRef.current.updateMapping(mapping);
        const solver = solverRef.current;
        const info = solver.getRigInfo(
          'active',
          activeRigRootRef.current?.name || 'Custom Character',
          activeRigRootRef.current?.name === 'StudioActor_ActionRig' ? 'procedural' : 'glb'
        );
        propsRef.current.onRigLoaded(info, { ...solver.mapping });
      },
      recalibrateRestPose: () => {
        if (!solverRef.current) return;
        solverRef.current.resetToRestPose();
        solverRef.current.calibrateRestPose();
      },
      getSolver: () => solverRef.current,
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

    // Animation loop with software-WebGL afterDraw pacing
    let frameId = 0;
    let disposed = false;
    let lastNow = performance.now();
    let lastUiSync = 0;
    const hipsWorldPos = new THREE.Vector3();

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
        isPlaying: playing,
        isLooping: looping,
        playbackSpeed: speed,
        syncToVideo: useVideoClock,
        isLiveTracking: live,
        solverSettings: settings,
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

      // Apply live webcam pose OR playback take pose onto the character skeleton
      const solver = solverRef.current;
      if (solver) {
        if (live && liveLandmarksRef.current) {
          solver.applyPose(liveLandmarksRef.current, dt, settings);
        } else if (take && take.frames.length > 0) {
          if (playing) {
            const vid = useVideoClock ? masterVideoRef.current : null;
            if (vid && vid.readyState >= 2 && !vid.paused && !vid.seeking && Number.isFinite(vid.currentTime)) {
              // Video element is the smooth hardware master clock — zero frame skips, zero drift
              const prevT = currentTimeRef.current;
              const nextT = Math.min(take.duration, Math.max(0, vid.currentTime));
              if (Math.abs(prevT - nextT) > 0.35) {
                // Clean loop wrap-around or seek jump — release stale foot pins & facing state
                solver.resetFilters();
              }
              currentTimeRef.current = nextT;
            } else if (!useVideoClock || !vid) {
              let nextT = currentTimeRef.current + dt * speed;
              if (nextT >= take.duration) {
                if (looping) {
                  nextT = nextT % Math.max(0.05, take.duration);
                  solver.resetFilters();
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
        }

        // Keep contact shadow centered under character hips
        if (contactShadow && solver.calibrated.hips) {
          solver.calibrated.hips.bone.getWorldPosition(hipsWorldPos);
          contactShadow.position.x = hipsWorldPos.x;
          contactShadow.position.z = hipsWorldPos.z;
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
      controls.dispose();
      envTex.dispose();
      renderer.dispose();
      if (renderer.domElement.parentNode === container) {
        container.removeChild(renderer.domElement);
      }
      viewportHandleRef.current = null;
    };
  }, [currentTimeRef, liveLandmarksRef, masterVideoRef, viewportHandleRef]);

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
