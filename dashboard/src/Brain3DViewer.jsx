import React, { useEffect, useRef, useState } from 'react';
import * as THREE from 'three';

/**
 * 3D Neural Cortex & Real-Time EEG Scrollytelling Visualizer
 *
 * Features:
 *  - Fixed Fullscreen Background Scrollytelling or Embedded Card Mode
 *  - Scroll-interpolated 3D camera trajectory through 6 distinct stages:
 *     1. Hero Overview
 *     2. Fp1 Electrode close-up with pulsing shockwaves
 *     3. 3D Waveform Ribbon oscilloscope weaving through space
 *     4. Dynamic thermal cognitive heatmap (Cyan -> Amber -> Red)
 *     5. Deep learning neural network tracts
 *     6. Mission control overview
 *  - Mouse parallax tilt for depth perception
 *  - Real-time voltage modulation from incoming ESP32 samples
 */
export default function Brain3DViewer({
  snapshot,
  rawSamples = [],
  signalQuality,
  mode = 'exg',
  isBackgroundScrollytelling = false,
  scrollProgress = 0,
  mousePos = { x: 0, y: 0 },
}) {
  const mountRef = useRef(null);
  const [viewMode, setViewMode] = useState('brain'); // 'brain' | 'ribbon'
  const [autoRotate, setAutoRotate] = useState(true);
  const animFrameRef = useRef(null);
  const sceneRef = useRef(null);
  const rendererRef = useRef(null);
  const brainMeshRef = useRef(null);
  const fp1NodeRef = useRef(null);
  const rippleMeshRef = useRef(null);
  const ribbonMeshRef = useRef(null);
  const particlesRef = useRef(null);
  const controlsStateRef = useRef({ isDragging: false, prevX: 0, prevY: 0, rotX: 0.15, rotY: 0.3, zoom: 1.0 });

  const scrollProgressRef = useRef(scrollProgress);
  scrollProgressRef.current = scrollProgress;

  const mousePosRef = useRef(mousePos);
  mousePosRef.current = mousePos;

  const currentLookAtRef = useRef(new THREE.Vector3(0, 0, 0));
  const latestSampleRef = useRef(0);
  latestSampleRef.current = rawSamples.length ? rawSamples[rawSamples.length - 1] : 0;

  const rawSamplesRef = useRef(rawSamples);
  rawSamplesRef.current = rawSamples;

  const fatigueScore = snapshot?.fatigue_score ?? 0.2;
  const stage = snapshot?.stage ?? 'Normal';
  const confidence = snapshot?.confidence ?? 0.85;

  useEffect(() => {
    const container = mountRef.current;
    if (!container) return;

    const width = isBackgroundScrollytelling ? window.innerWidth : (container.clientWidth || 600);
    const height = isBackgroundScrollytelling ? window.innerHeight : (container.clientHeight || 340);

    // ── 1. Scene & Camera ─────────────────────────────────────────
    const scene = new THREE.Scene();
    sceneRef.current = scene;
    scene.fog = new THREE.FogExp2(0x040713, 0.032);

    const camera = new THREE.PerspectiveCamera(45, width / height, 0.1, 100);
    camera.position.set(0, 0.4, 5.0);

    // ── 2. Renderer ──────────────────────────────────────────────
    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    renderer.setSize(width, height);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.setClearColor(0x000000, 0);
    container.innerHTML = '';
    container.appendChild(renderer.domElement);
    rendererRef.current = renderer;

    // ── 3. Lighting ──────────────────────────────────────────────
    const ambientLight = new THREE.AmbientLight(0x1e293b, 1.8);
    scene.add(ambientLight);

    const dirLight1 = new THREE.DirectionalLight(0x38bdf8, 2.2);
    dirLight1.position.set(5, 8, 5);
    scene.add(dirLight1);

    const dirLight2 = new THREE.DirectionalLight(0xa78bfa, 1.6);
    dirLight2.position.set(-5, -4, -4);
    scene.add(dirLight2);

    const fp1Light = new THREE.PointLight(0x00f0ff, 3.5, 4.5);
    fp1Light.position.set(-0.6, 0.7, 1.7);
    scene.add(fp1Light);

    // ── 4. 3D Brain Cortex Geometry ──────────────────────────────
    const brainGroup = new THREE.Group();
    scene.add(brainGroup);

    function createHemisphere(isLeft) {
      const geo = new THREE.SphereGeometry(1.25, 48, 48);
      const pos = geo.attributes.position;
      const v = new THREE.Vector3();

      for (let i = 0; i < pos.count; i++) {
        v.fromBufferAttribute(pos, i);
        v.x = isLeft ? -Math.abs(v.x) * 0.92 - 0.05 : Math.abs(v.x) * 0.92 + 0.05;
        v.z *= 1.28;
        v.y *= 0.95;

        if (v.y < 0 && Math.abs(v.x) > 0.4) {
          v.x *= 1.15;
        }

        const wrinkle =
          Math.sin(v.x * 9.0) * Math.cos(v.y * 9.0) * Math.sin(v.z * 8.0) * 0.045 +
          Math.sin(v.x * 16.0 + v.z * 12.0) * 0.02;
        v.addScaledVector(v.clone().normalize(), wrinkle);

        pos.setXYZ(i, v.x, v.y, v.z);
      }
      geo.computeVertexNormals();
      return geo;
    }

    const leftGeo = createHemisphere(true);
    const rightGeo = createHemisphere(false);

    const brainMat = new THREE.MeshPhysicalMaterial({
      color: 0x1e3a8a,
      emissive: 0x0f172a,
      emissiveIntensity: 0.45,
      roughness: 0.25,
      metalness: 0.15,
      transmission: 0.65,
      transparent: true,
      opacity: 0.78,
    });

    const wireMat = new THREE.MeshBasicMaterial({
      color: 0x38bdf8,
      wireframe: true,
      transparent: true,
      opacity: 0.16,
    });

    const leftHem = new THREE.Mesh(leftGeo, brainMat);
    const rightHem = new THREE.Mesh(rightGeo, brainMat);
    const leftWire = new THREE.Mesh(leftGeo, wireMat);
    const rightWire = new THREE.Mesh(rightGeo, wireMat);

    brainGroup.add(leftHem, rightHem, leftWire, rightWire);
    brainMeshRef.current = { leftHem, rightHem, brainMat, wireMat, brainGroup };

    // ── 5. 10-20 EEG Electrodes ──────────────────────────────────
    const electrodeNodes = [
      { name: 'Fp1 (ESP32)', pos: [-0.48, 0.55, 1.48], isESP32: true },
      { name: 'Fp2', pos: [0.48, 0.55, 1.48] },
      { name: 'Fz', pos: [0.0, 1.15, 0.75] },
      { name: 'Cz', pos: [0.0, 1.30, 0.0] },
      { name: 'Pz', pos: [0.0, 1.05, -0.95] },
      { name: 'O1', pos: [-0.55, 0.25, -1.50] },
      { name: 'Oz', pos: [0.0, 0.28, -1.55] },
      { name: 'O2', pos: [0.55, 0.25, -1.50] },
      { name: 'C3', pos: [-1.05, 0.85, 0.0] },
      { name: 'C4', pos: [1.05, 0.85, 0.0] },
      { name: 'T3', pos: [-1.22, 0.0, 0.1] },
      { name: 'T4', pos: [1.22, 0.0, 0.1] },
    ];

    electrodeNodes.forEach(e => {
      const nodeGeo = new THREE.SphereGeometry(e.isESP32 ? 0.09 : 0.045, 16, 16);
      const nodeMat = new THREE.MeshStandardMaterial({
        color: e.isESP32 ? 0x00f0ff : 0x94a3b8,
        emissive: e.isESP32 ? 0x00f0ff : 0x475569,
        emissiveIntensity: e.isESP32 ? 1.8 : 0.4,
        roughness: 0.2,
      });
      const nodeMesh = new THREE.Mesh(nodeGeo, nodeMat);
      nodeMesh.position.set(...e.pos);
      brainGroup.add(nodeMesh);

      if (e.isESP32) {
        fp1NodeRef.current = nodeMesh;

        const ringGeo = new THREE.RingGeometry(0.1, 0.16, 32);
        const ringMat = new THREE.MeshBasicMaterial({
          color: 0x00f0ff,
          side: THREE.DoubleSide,
          transparent: true,
          opacity: 0.8,
        });
        const ringMesh = new THREE.Mesh(ringGeo, ringMat);
        ringMesh.position.set(...e.pos);
        ringMesh.lookAt(0, 0, 3);
        brainGroup.add(ringMesh);
        rippleMeshRef.current = ringMesh;
      }
    });

    // ── 6. Neural Synaptic Particles ──────────────────────────────
    const particleCount = 320;
    const particleGeo = new THREE.BufferGeometry();
    const particlePos = new Float32Array(particleCount * 3);
    const particleVels = [];

    for (let i = 0; i < particleCount; i++) {
      const theta = Math.random() * Math.PI * 2;
      const phi = Math.acos(Math.random() * 2 - 1);
      const r = 1.05 + Math.random() * 0.45;
      particlePos[i * 3] = r * Math.sin(phi) * Math.cos(theta);
      particlePos[i * 3 + 1] = r * Math.sin(phi) * Math.sin(theta);
      particlePos[i * 3 + 2] = r * Math.cos(phi) * 1.25;
      particleVels.push({
        vx: (Math.random() - 0.5) * 0.007,
        vy: (Math.random() - 0.5) * 0.007,
        vz: (Math.random() - 0.5) * 0.007,
      });
    }

    particleGeo.setAttribute('position', new THREE.BufferAttribute(particlePos, 3));
    const particleMat = new THREE.PointsMaterial({
      color: 0x38bdf8,
      size: 0.048,
      transparent: true,
      opacity: 0.75,
      blending: THREE.AdditiveBlending,
    });
    const particles = new THREE.Points(particleGeo, particleMat);
    brainGroup.add(particles);
    particlesRef.current = { particles, particleVels };

    // ── 7. 3D Waveform Ribbon ────────────────────────────────────
    const ribbonPoints = 128;
    const ribbonGeo = new THREE.PlaneGeometry(3.6, 1.4, ribbonPoints - 1, 12);
    const ribbonMat = new THREE.MeshStandardMaterial({
      color: 0x00f0ff,
      emissive: 0x0369a1,
      emissiveIntensity: 0.7,
      wireframe: true,
      side: THREE.DoubleSide,
      transparent: true,
      opacity: 0.9,
    });
    const ribbonMesh = new THREE.Mesh(ribbonGeo, ribbonMat);
    ribbonMesh.position.set(0, 0, 0);
    ribbonMesh.rotation.x = -Math.PI * 0.28;
    ribbonMesh.visible = false;
    scene.add(ribbonMesh);
    ribbonMeshRef.current = ribbonMesh;

    // ── 8. Interactive Orbit (Card Mode) ──────────────────────────
    const controls = controlsStateRef.current;
    function onPointerDown(e) {
      controls.isDragging = true;
      controls.prevX = e.clientX;
      controls.prevY = e.clientY;
    }
    function onPointerMove(e) {
      if (!controls.isDragging) return;
      const deltaX = e.clientX - controls.prevX;
      const deltaY = e.clientY - controls.prevY;
      controls.prevX = e.clientX;
      controls.prevY = e.clientY;
      controls.rotY += deltaX * 0.008;
      controls.rotX += deltaY * 0.008;
      controls.rotX = Math.max(-1.1, Math.min(1.1, controls.rotX));
    }
    function onPointerUp() {
      controls.isDragging = false;
    }
    function onWheel(e) {
      if (isBackgroundScrollytelling) return;
      e.preventDefault();
      controls.zoom = Math.max(0.65, Math.min(1.8, controls.zoom + e.deltaY * 0.001));
    }

    const dom = renderer.domElement;
    if (!isBackgroundScrollytelling) {
      dom.addEventListener('pointerdown', onPointerDown);
      window.addEventListener('pointermove', onPointerMove);
      window.addEventListener('pointerup', onPointerUp);
      dom.addEventListener('wheel', onWheel, { passive: false });
    }

    // ── 9. Render & Scrollytelling Animation Loop ─────────────────
    const startTime = performance.now();

    function animate() {
      animFrameRef.current = requestAnimationFrame(animate);
      const elapsed = (performance.now() - startTime) * 0.001;

      // ── Scrollytelling Camera Interpolation ──
      if (isBackgroundScrollytelling) {
        const p = Math.max(0, Math.min(1, scrollProgressRef.current));
        const targetCam = new THREE.Vector3(0, 0.4, 5.0);
        const targetLook = new THREE.Vector3(0, 0, 0);
        let showRibbon = false;

        if (p < 0.20) {
          // Stage 0: Hero Overview
          const t = p / 0.20;
          targetCam.set(0, 0.4, 5.0 - t * 0.4);
          targetLook.set(0, 0, 0);
          brainGroup.rotation.y = elapsed * 0.25;
          brainGroup.rotation.x = 0.15;
        } else if (p < 0.42) {
          // Stage 1: Hardware & Fp1 Forehead Electrode Zoom
          const t = (p - 0.20) / 0.22;
          targetCam.lerpVectors(
            new THREE.Vector3(0, 0.4, 4.6),
            new THREE.Vector3(-1.05, 0.75, 2.3),
            t
          );
          targetLook.lerpVectors(
            new THREE.Vector3(0, 0, 0),
            new THREE.Vector3(-0.48, 0.55, 1.48),
            t
          );
          brainGroup.rotation.y = THREE.MathUtils.lerp(brainGroup.rotation.y, 0.4, 0.05);
          brainGroup.rotation.x = THREE.MathUtils.lerp(brainGroup.rotation.x, -0.1, 0.05);
        } else if (p < 0.65) {
          // Stage 2: 3D Waveform Ribbon & Noise DSP
          const t = (p - 0.42) / 0.23;
          targetCam.lerpVectors(
            new THREE.Vector3(-1.05, 0.75, 2.3),
            new THREE.Vector3(1.4, 1.1, 3.4),
            t
          );
          targetLook.lerpVectors(
            new THREE.Vector3(-0.48, 0.55, 1.48),
            new THREE.Vector3(0.2, 0, 0),
            t
          );
          showRibbon = t > 0.35;
        } else if (p < 0.85) {
          // Stage 3: Cognitive Thermal Heatmap
          const t = (p - 0.65) / 0.20;
          targetCam.lerpVectors(
            new THREE.Vector3(1.4, 1.1, 3.4),
            new THREE.Vector3(0, 1.9, 4.3),
            t
          );
          targetLook.lerpVectors(
            new THREE.Vector3(0.2, 0, 0),
            new THREE.Vector3(0, 0, 0),
            t
          );
          brainGroup.rotation.y = elapsed * 0.3;
          brainGroup.rotation.x = 0.35;
        } else {
          // Stage 4: Mission Control Deck
          const t = (p - 0.85) / 0.15;
          targetCam.lerpVectors(
            new THREE.Vector3(0, 1.9, 4.3),
            new THREE.Vector3(0, 0.8, 5.0),
            t
          );
          targetLook.set(0, 0, 0);
          brainGroup.rotation.y = elapsed * 0.18;
          brainGroup.rotation.x = 0.1;
        }

        // Apply subtle mouse parallax
        const mx = (mousePosRef.current?.x || 0) * 0.4;
        const my = (mousePosRef.current?.y || 0) * 0.3;
        targetCam.x += mx;
        targetCam.y -= my;

        camera.position.lerp(targetCam, 0.08);
        currentLookAtRef.current.lerp(targetLook, 0.08);
        camera.lookAt(currentLookAtRef.current);

        // Toggle ribbon vs brain
        if (brainMeshRef.current && ribbonMeshRef.current) {
          brainMeshRef.current.brainGroup.visible = !showRibbon;
          ribbonMeshRef.current.visible = showRibbon;
        }
      } else {
        // Embedded Card Mode Controls
        camera.position.z = 5.2 * controls.zoom;
        if (autoRotate && !controls.isDragging) {
          controls.rotY += 0.004;
        }
        brainGroup.rotation.y = controls.rotY;
        brainGroup.rotation.x = controls.rotX;
      }

      // Pulse Fp1 node with live voltage
      if (fp1NodeRef.current) {
        const latest = latestSampleRef.current;
        const pulse = 1.0 + Math.min(0.8, Math.abs(latest) * 0.015);
        fp1NodeRef.current.scale.set(pulse, pulse, pulse);
      }

      // Circular ripple expanding from Fp1
      if (rippleMeshRef.current) {
        const rippleScale = 1.0 + (elapsed * 2.2) % 2.5;
        rippleMeshRef.current.scale.set(rippleScale, rippleScale, 1);
        rippleMeshRef.current.material.opacity = Math.max(0, 1.0 - rippleScale / 3.5);
      }

      // Synaptic Particles Motion
      if (particlesRef.current) {
        const { particles: pts, particleVels: vels } = particlesRef.current;
        const pPos = pts.geometry.attributes.position.array;
        const speedMult = 1.0 - Math.min(0.65, fatigueScore * 0.7);

        for (let i = 0; i < particleCount; i++) {
          pPos[i * 3] += vels[i].vx * speedMult;
          pPos[i * 3 + 1] += vels[i].vy * speedMult;
          pPos[i * 3 + 2] += vels[i].vz * speedMult;

          const dist = Math.sqrt(
            pPos[i * 3] ** 2 + pPos[i * 3 + 1] ** 2 + (pPos[i * 3 + 2] / 1.25) ** 2
          );
          if (dist > 1.45 || dist < 0.95) {
            vels[i].vx *= -1;
            vels[i].vy *= -1;
            vels[i].vz *= -1;
          }
        }
        pts.geometry.attributes.position.needsUpdate = true;
      }

      // 3D Ribbon Oscilloscope deformation
      if (ribbonMeshRef.current && ribbonMeshRef.current.visible) {
        const rPos = ribbonMeshRef.current.geometry.attributes.position;
        const segs = ribbonPoints;
        const curSamples = rawSamplesRef.current;
        const ptsCount = curSamples.length;

        for (let i = 0; i < segs; i++) {
          const sampleIdx = Math.floor((i / segs) * ptsCount);
          const val = ptsCount > 0 ? (curSamples[sampleIdx] || 0) * 0.012 : Math.sin(i * 0.2 + elapsed * 4) * 0.2;
          for (let j = 0; j <= 12; j++) {
            const vertIdx = i * 13 + j;
            if (vertIdx < rPos.count) {
              rPos.setZ(vertIdx, val * (1.0 - (j - 6) ** 2 / 36));
            }
          }
        }
        rPos.needsUpdate = true;
      }

      renderer.render(scene, camera);
    }

    animate();

    function handleResize() {
      if (!container) return;
      const w = isBackgroundScrollytelling ? window.innerWidth : container.clientWidth;
      const h = isBackgroundScrollytelling ? window.innerHeight : container.clientHeight;
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
    }
    window.addEventListener('resize', handleResize);

    return () => {
      cancelAnimationFrame(animFrameRef.current);
      window.removeEventListener('resize', handleResize);
      if (!isBackgroundScrollytelling) {
        dom.removeEventListener('pointerdown', onPointerDown);
        window.removeEventListener('pointermove', onPointerMove);
        window.removeEventListener('pointerup', onPointerUp);
        dom.removeEventListener('wheel', onWheel);
      }
      if (rendererRef.current?.domElement) {
        rendererRef.current.dispose();
      }
    };
  }, [isBackgroundScrollytelling]); // eslint-disable-line

  // ── Update 3D Heatmap colors based on live Fatigue Score ────────
  useEffect(() => {
    if (!brainMeshRef.current) return;
    const { brainMat, wireMat } = brainMeshRef.current;

    let targetColor, targetEmissive, targetWire;
    if (fatigueScore < 0.5) {
      targetColor = new THREE.Color(0x0f2b48);
      targetEmissive = new THREE.Color(0x0284c7);
      targetWire = new THREE.Color(0x38bdf8);
    } else if (fatigueScore < 0.75) {
      targetColor = new THREE.Color(0x3f2d11);
      targetEmissive = new THREE.Color(0xd97706);
      targetWire = new THREE.Color(0xfbbf24);
    } else {
      targetColor = new THREE.Color(0x450a0a);
      targetEmissive = new THREE.Color(0xdc2626);
      targetWire = new THREE.Color(0xf87171);
    }

    brainMat.color.lerp(targetColor, 0.35);
    brainMat.emissive.lerp(targetEmissive, 0.35);
    wireMat.color.lerp(targetWire, 0.35);
  }, [fatigueScore]);

  // If in Scrollytelling Background mode, return fixed full-viewport canvas
  if (isBackgroundScrollytelling) {
    return (
      <div
        ref={mountRef}
        style={{
          position: 'fixed',
          top: 0,
          left: 0,
          width: '100vw',
          height: '100vh',
          zIndex: 0,
          pointerEvents: 'none',
          overflow: 'hidden',
        }}
      />
    );
  }

  const stateColor = stage === 'Fatigue' ? '#ef4444' : stage === 'EarlyFatigue' ? '#f59e0b' : '#22c55e';

  return (
    <div className="card" style={{
      position: 'relative',
      padding: '0',
      overflow: 'hidden',
      background: 'radial-gradient(ellipse at center, #111d35 0%, #0a0f1d 75%)',
      border: '1px solid #1e3a5f',
      boxShadow: '0 8px 32px rgba(0, 0, 0, 0.45)',
    }}>
      {/* 3D Viewport Controls & Status Header */}
      <div style={{
        position: 'absolute',
        top: '0.8rem',
        left: '1rem',
        right: '1rem',
        display: 'flex',
        justifyContent: 'space-between',
        alignItems: 'center',
        zIndex: 10,
        pointerEvents: 'none',
      }}>
        <div style={{ pointerEvents: 'auto' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
            <span style={{ fontSize: '1rem' }}>🧠</span>
            <span style={{ fontWeight: 700, fontSize: '0.88rem', letterSpacing: '0.05em', color: '#60a5fa' }}>
              3D NEURAL TOPOGRAPHY & CORTEX
            </span>
            <span style={{
              background: 'rgba(0,0,0,0.6)',
              border: `1px solid ${stateColor}`,
              color: stateColor,
              fontSize: '0.65rem',
              fontWeight: 700,
              padding: '0.15rem 0.5rem',
              borderRadius: 10,
            }}>
              {stage.toUpperCase()} ({(fatigueScore * 100).toFixed(0)}%)
            </span>
          </div>
          <div style={{ fontSize: '0.68rem', color: '#94a3b8', marginTop: 2 }}>
            Drag to rotate 360° · Scroll to zoom · Fp1 Forehead active
          </div>
        </div>

        <div style={{ display: 'flex', gap: '0.4rem', pointerEvents: 'auto' }}>
          <button
            className={`btn ${viewMode === 'brain' ? 'btn-accent' : ''}`}
            onClick={() => setViewMode('brain')}
            style={{ fontSize: '0.68rem', padding: '0.25rem 0.6rem' }}
          >
            🧠 3D Cortex
          </button>
          <button
            className={`btn ${viewMode === 'ribbon' ? 'btn-accent' : ''}`}
            onClick={() => setViewMode('ribbon')}
            style={{ fontSize: '0.68rem', padding: '0.25rem 0.6rem' }}
          >
            〰 3D Ribbon
          </button>
          <button
            className="btn"
            onClick={() => setAutoRotate(r => !r)}
            style={{ fontSize: '0.68rem', padding: '0.25rem 0.55rem' }}
            title="Toggle 3D auto-spin"
          >
            {autoRotate ? '⏸ Spin' : '▶ Spin'}
          </button>
        </div>
      </div>

      <div ref={mountRef} style={{ width: '100%', height: '360px', cursor: 'grab' }} />

      <div style={{
        position: 'absolute',
        bottom: '0.7rem',
        left: '1rem',
        right: '1rem',
        display: 'flex',
        justifyContent: 'space-between',
        alignItems: 'center',
        flexWrap: 'wrap',
        gap: '0.5rem',
        background: 'rgba(10, 15, 29, 0.85)',
        backdropFilter: 'blur(8px)',
        border: '1px solid rgba(255, 255, 255, 0.08)',
        borderRadius: 6,
        padding: '0.45rem 0.8rem',
        fontSize: '0.7rem',
        zIndex: 10,
      }}>
        <div style={{ display: 'flex', gap: '1rem', alignItems: 'center' }}>
          <div>
            <span style={{ color: 'var(--text-muted)' }}>Fp1 Amplitude:</span>{' '}
            <strong style={{ color: '#00f0ff', fontFamily: 'var(--font-mono)' }}>
              {(rawSamples.length ? rawSamples[rawSamples.length - 1] : 0).toFixed(1)} µV
            </strong>
          </div>
          <div>
            <span style={{ color: 'var(--text-muted)' }}>Dominant Rhythm:</span>{' '}
            <strong style={{ color: fatigueScore > 0.5 ? '#f59e0b' : '#38bdf8' }}>
              {fatigueScore > 0.65 ? 'Theta (4-7 Hz)' : (fatigueScore > 0.45 ? 'Alpha (8-12 Hz)' : 'Beta (13-30 Hz)')}
            </strong>
          </div>
          <div>
            <span style={{ color: 'var(--text-muted)' }}>Confidence:</span>{' '}
            <strong style={{ color: '#22c55e' }}>{(confidence * 100).toFixed(1)}%</strong>
          </div>
        </div>

        {signalQuality && (
          <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
            <span style={{ color: 'var(--text-muted)' }}>Wire Contact:</span>
            <span style={{
              display: 'inline-flex',
              alignItems: 'center',
              gap: 4,
              color: signalQuality.color,
              fontWeight: 600,
            }}>
              <span style={{
                width: 6, height: 6, borderRadius: '50%',
                background: signalQuality.color,
                boxShadow: `0 0 6px ${signalQuality.color}`,
              }}/>
              {signalQuality.qualityPct}% · {signalQuality.status}
            </span>
          </div>
        )}
      </div>
    </div>
  );
}
