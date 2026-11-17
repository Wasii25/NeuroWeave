import React, { useState, useEffect } from 'react';

const BOOT_LOGS = [
  { time: '0.00s', tag: 'CORE', text: 'Initializing NeuroWeave Cortex OS v2.4 (256Hz Kernel)...' },
  { time: '0.24s', tag: 'GPU',  text: 'WebGL 2.0 Neural Shader Pipeline & 3D Cortex Loaded' },
  { time: '0.48s', tag: 'DSP',  text: 'Calibrating 0.5Hz DC Blocker + Twin 50/60Hz Notch Filters' },
  { time: '0.72s', tag: 'HW',   text: 'Scanning USB Serial Bus: Probing for ESP32 UART on GPIO 34...' },
  { time: '0.96s', tag: 'AI',   text: 'InterpretableCNN Initialized (LOSO 82.4% · Few-Shot 86.8%)' },
  { time: '1.20s', tag: 'SYS',  text: 'Neural telemetry link synchronized. System Ready.' },
];

export default function CinematicBootIntro({ onComplete }) {
  const [step, setStep] = useState(0);
  const [progress, setProgress] = useState(0);
  const [fadeOut, setFadeOut] = useState(false);

  useEffect(() => {
    // Progress bar and logs timer
    const interval = setInterval(() => {
      setProgress(p => {
        if (p >= 100) {
          clearInterval(interval);
          return 100;
        }
        return p + 4;
      });
    }, 45);

    return () => clearInterval(interval);
  }, []);

  useEffect(() => {
    // Log items sequence
    const logInterval = setInterval(() => {
      setStep(s => {
        if (s < BOOT_LOGS.length) return s + 1;
        clearInterval(logInterval);
        return s;
      });
    }, 280);

    return () => clearInterval(logInterval);
  }, []);

  useEffect(() => {
    if (progress >= 100 && step >= BOOT_LOGS.length) {
      const timeout = setTimeout(() => {
        handleEnter();
      }, 700);
      return () => clearTimeout(timeout);
    }
  }, [progress, step]); // eslint-disable-line

  const handleEnter = () => {
    setFadeOut(true);
    setTimeout(() => {
      onComplete?.();
    }, 600);
  };

  return (
    <div style={{
      position: 'fixed',
      inset: 0,
      zIndex: 99999,
      background: '#030611',
      display: 'flex',
      flexDirection: 'column',
      alignItems: 'center',
      justifyContent: 'center',
      opacity: fadeOut ? 0 : 1,
      transform: fadeOut ? 'scale(1.08)' : 'scale(1)',
      transition: 'opacity 0.6s cubic-bezier(0.16, 1, 0.3, 1), transform 0.6s cubic-bezier(0.16, 1, 0.3, 1)',
      pointerEvents: fadeOut ? 'none' : 'auto',
      userSelect: 'none',
      padding: '2rem',
    }}>
      {/* Background Cybernetic Radial Glow */}
      <div style={{
        position: 'absolute',
        width: 600,
        height: 600,
        borderRadius: '50%',
        background: 'radial-gradient(circle, rgba(0, 240, 255, 0.12) 0%, rgba(56, 189, 248, 0.03) 50%, transparent 70%)',
        filter: 'blur(40px)',
        pointerEvents: 'none',
      }} />

      {/* Rotating Cybernetic HUD Rings */}
      <div style={{ position: 'relative', width: 180, height: 180, marginBottom: '2rem' }}>
        <svg width="180" height="180" viewBox="0 0 180 180" style={{ position: 'absolute', inset: 0, animation: 'spin 12s linear infinite' }}>
          <circle cx="90" cy="90" r="80" fill="none" stroke="rgba(56, 189, 248, 0.2)" strokeWidth="1.5" strokeDasharray="8 6" />
          <circle cx="90" cy="90" r="70" fill="none" stroke="rgba(0, 240, 255, 0.4)" strokeWidth="1" strokeDasharray="30 15 10 15" />
        </svg>
        <svg width="180" height="180" viewBox="0 0 180 180" style={{ position: 'absolute', inset: 0, animation: 'spin-reverse 8s linear infinite' }}>
          <circle cx="90" cy="90" r="60" fill="none" stroke="rgba(168, 85, 247, 0.35)" strokeWidth="1.5" strokeDasharray="14 10" />
        </svg>

        {/* Center Glowing Logo */}
        <div style={{
          position: 'absolute',
          inset: 0,
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'center',
          fontSize: '3.2rem',
          filter: 'drop-shadow(0 0 20px rgba(0, 240, 255, 0.8))',
          animation: 'logo-float 2.5s ease-in-out infinite',
        }}>
          🧠
        </div>
      </div>

      {/* Brand Title */}
      <div style={{ textAlign: 'center', marginBottom: '1.25rem' }}>
        <h1 style={{
          fontFamily: 'var(--font-display)',
          fontSize: '1.75rem',
          fontWeight: 900,
          letterSpacing: '0.12em',
          background: 'linear-gradient(135deg, #ffffff 40%, #00f0ff 100%)',
          WebkitBackgroundClip: 'text',
          WebkitTextFillColor: 'transparent',
          marginBottom: '0.35rem',
        }}>
          NEUROWEAVE CORTEX OS
        </h1>
        <div style={{
          fontSize: '0.78rem',
          fontFamily: 'var(--font-mono)',
          color: 'var(--neon-blue)',
          letterSpacing: '0.08em',
        }}>
          REAL-TIME EEG HARDWARE & 3D NEURAL INTERFACE
        </div>
      </div>

      {/* Terminal Boot Log Output */}
      <div style={{
        width: '100%',
        maxWidth: 540,
        background: 'rgba(8, 14, 26, 0.85)',
        border: '1px solid rgba(56, 189, 248, 0.25)',
        borderRadius: 8,
        padding: '0.9rem 1.2rem',
        fontFamily: 'var(--font-mono)',
        fontSize: '0.72rem',
        boxShadow: '0 8px 32px rgba(0, 0, 0, 0.5), inset 0 0 16px rgba(0, 240, 255, 0.05)',
        marginBottom: '1.25rem',
      }}>
        <div style={{ display: 'flex', gap: 6, marginBottom: '0.65rem' }}>
          <span style={{ width: 10, height: 10, borderRadius: '50%', background: '#ef4444' }} />
          <span style={{ width: 10, height: 10, borderRadius: '50%', background: '#f59e0b' }} />
          <span style={{ width: 10, height: 10, borderRadius: '50%', background: '#10b981' }} />
          <span style={{ color: 'var(--text-muted)', fontSize: '0.62rem', marginLeft: 8 }}>boot_diagnostics.log</span>
        </div>

        <div style={{ display: 'flex', flexDirection: 'column', gap: 4 }}>
          {BOOT_LOGS.slice(0, step).map((log, i) => (
            <div key={i} style={{ color: i === step - 1 ? '#38bdf8' : 'var(--text-dim)', lineHeight: 1.4 }}>
              <span style={{ color: 'var(--text-muted)' }}>[{log.time}]</span>{' '}
              <span style={{ color: 'var(--neon-cyan)', fontWeight: 700 }}>[{log.tag}]</span>{' '}
              <span>{log.text}</span>
            </div>
          ))}
          {step < BOOT_LOGS.length && (
            <div style={{ color: 'var(--neon-cyan)', animation: 'radar-pulse 0.8s infinite' }}>
              &gt; Loading subsystem components...
            </div>
          )}
        </div>
      </div>

      {/* Progress Bar */}
      <div style={{ width: '100%', maxWidth: 540, marginBottom: '1.25rem' }}>
        <div style={{
          display: 'flex',
          justifyContent: 'space-between',
          fontSize: '0.68rem',
          fontFamily: 'var(--font-mono)',
          color: 'var(--text-muted)',
          marginBottom: 4,
        }}>
          <span>SYSTEM INITIALIZATION</span>
          <span style={{ color: 'var(--neon-cyan)', fontWeight: 700 }}>{progress}%</span>
        </div>
        <div style={{
          height: 5,
          background: 'rgba(255, 255, 255, 0.08)',
          borderRadius: 999,
          overflow: 'hidden',
        }}>
          <div style={{
            height: '100%',
            width: `${progress}%`,
            background: 'linear-gradient(90deg, #0284c7 0%, #00f0ff 100%)',
            boxShadow: '0 0 12px #00f0ff',
            transition: 'width 0.1s linear',
          }} />
        </div>
      </div>

      {/* Enter / Skip Button */}
      <button
        onClick={handleEnter}
        style={{
          background: 'linear-gradient(135deg, rgba(2, 132, 199, 0.5) 0%, rgba(37, 99, 235, 0.6) 100%)',
          border: '1px solid #38bdf8',
          color: '#ffffff',
          padding: '0.55rem 1.6rem',
          borderRadius: 6,
          fontSize: '0.78rem',
          fontWeight: 700,
          fontFamily: 'var(--font-display)',
          letterSpacing: '0.08em',
          cursor: 'pointer',
          boxShadow: '0 0 20px rgba(56, 189, 248, 0.35)',
          transition: 'all 0.2s cubic-bezier(0.4, 0, 0.2, 1)',
        }}
        onMouseEnter={e => {
          e.currentTarget.style.boxShadow = '0 0 30px rgba(0, 240, 255, 0.6)';
          e.currentTarget.style.transform = 'translateY(-2px)';
        }}
        onMouseLeave={e => {
          e.currentTarget.style.boxShadow = '0 0 20px rgba(56, 189, 248, 0.35)';
          e.currentTarget.style.transform = 'translateY(0)';
        }}
      >
        ⚡ SKIP / ENTER 3D CORTEX
      </button>
    </div>
  );
}
