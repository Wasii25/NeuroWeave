import React, { useEffect, useState } from 'react';
import presentationCssUrl from './presentation/presentation.css?url';
import SadTDashboard from './SadTDashboard';
import ExgPillPresentation from './presentation/ExgPillApp';

const BOOT_KEY = 'neuroweave_boot_seen_v1';

function ModeSwitch({ uiMode, onChange }) {
  const btn = (id, label) => (
    <button
      type="button"
      className={`btn ${uiMode === id ? 'btn-accent' : ''}`}
      onClick={() => onChange(id)}
      style={{ fontSize: '0.72rem', whiteSpace: 'nowrap' }}
    >
      {label}
    </button>
  );

  return (
    <div
      style={{
        display: 'inline-flex',
        gap: 6,
        alignItems: 'center',
        padding: '0.15rem',
        borderRadius: 8,
        border: '1px solid rgba(148, 163, 184, 0.35)',
        background: 'rgba(15, 23, 42, 0.55)',
      }}
      title="Switch UI mode"
    >
      {btn('exg-pill', '⬡ EXG Pill')}
      {btn('sadt', '⬡ SADT API')}
    </div>
  );
}

export default function App() {
  const [uiMode, setUiMode] = useState('exg-pill');
  const [showIntro, setShowIntro] = useState(() => {
    try {
      return sessionStorage.getItem(BOOT_KEY) !== '1';
    } catch {
      return true;
    }
  });

  // Swap presentation theme CSS so SADT's index.css is not permanently overridden.
  useEffect(() => {
    const id = 'exg-pill-theme';
    const existing = document.getElementById(id);
    if (uiMode === 'exg-pill') {
      if (!existing) {
        const link = document.createElement('link');
        link.id = id;
        link.rel = 'stylesheet';
        link.href = presentationCssUrl;
        document.head.appendChild(link);
      }
    } else if (existing) {
      existing.remove();
    }
  }, [uiMode]);

  const finishIntro = () => {
    try {
      sessionStorage.setItem(BOOT_KEY, '1');
    } catch {
      /* ignore */
    }
    setShowIntro(false);
  };

  const headerExtra = (
    <ModeSwitch
      uiMode={uiMode}
      onChange={(next) => {
        setUiMode(next);
        if (next === 'sadt') finishIntro();
      }}
    />
  );

  if (uiMode === 'sadt') {
    return <SadTDashboard headerExtra={headerExtra} />;
  }

  return (
    <ExgPillPresentation
      showIntro={showIntro}
      onIntroComplete={finishIntro}
      headerExtra={headerExtra}
    />
  );
}
