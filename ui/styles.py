"""Custom CSS. Uses semi-transparent colours so it looks right in both Streamlit light and dark themes."""

CSS = """
<style>
:root {
  --pp-primary: #6C5CE7;
  --pp-primary-2: #00B4D8;
  --pp-good: #2BB673;
  --pp-warn: #F4A261;
  --pp-bad: #E76F51;
  --pp-card: rgba(127, 127, 127, 0.07);
  --pp-border: rgba(127, 127, 127, 0.22);
}
.block-container { padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1300px; }
h1, h2, h3 { letter-spacing: -0.01em; }

.pp-hero {
  border-radius: 16px; padding: 1.3rem 1.5rem; margin-bottom: 1.1rem;
  background: linear-gradient(120deg, rgba(108,92,231,0.16), rgba(0,180,216,0.12));
  border: 1px solid var(--pp-border);
}
.pp-hero h1 { margin: 0 0 .25rem 0; font-size: 1.75rem; }
.pp-hero p { margin: 0; opacity: .85; }

.pp-card {
  background: var(--pp-card); border: 1px solid var(--pp-border); border-radius: 14px;
  padding: 1rem 1.1rem; height: 100%;
}
.pp-card .pp-label { font-size: .78rem; text-transform: uppercase; letter-spacing: .06em; opacity: .7; }
.pp-card .pp-value { font-size: 1.65rem; font-weight: 700; margin-top: .15rem; }
.pp-card .pp-sub { font-size: .82rem; opacity: .75; margin-top: .1rem; }

.pp-best { border: 2px solid var(--pp-good) !important; background: rgba(43,182,115,0.10) !important; }
.pp-badge {
  display: inline-block; padding: .12rem .55rem; border-radius: 999px; font-size: .75rem; font-weight: 600;
  border: 1px solid var(--pp-border); margin-right: .3rem;
}
.pp-badge.good { background: rgba(43,182,115,.16); color: var(--pp-good); border-color: rgba(43,182,115,.4); }
.pp-badge.warn { background: rgba(244,162,97,.16); color: var(--pp-warn); border-color: rgba(244,162,97,.4); }
.pp-badge.bad  { background: rgba(231,111,81,.16); color: var(--pp-bad);  border-color: rgba(231,111,81,.4); }
.pp-badge.info { background: rgba(108,92,231,.14); color: var(--pp-primary); border-color: rgba(108,92,231,.35); }

.pp-demo {
  border-left: 4px solid var(--pp-warn); background: rgba(244,162,97,.12);
  padding: .6rem .9rem; border-radius: 8px; margin: .4rem 0 .9rem 0; font-size: .9rem;
}
.pp-empty {
  text-align: center; padding: 2.2rem 1rem; border: 1px dashed var(--pp-border); border-radius: 14px; opacity: .9;
}
.pp-empty .pp-icon { font-size: 2.2rem; }
.pp-step { display:inline-block; padding:.25rem .6rem; border-radius:8px; background: var(--pp-card);
  border:1px solid var(--pp-border); font-size:.8rem; margin:.15rem; }
.pp-step.active { background: rgba(108,92,231,.18); border-color: rgba(108,92,231,.5); font-weight:600; }
section[data-testid="stSidebar"] .pp-brand { font-size: 1.35rem; font-weight: 800; }
section[data-testid="stSidebar"] .pp-brand span { color: var(--pp-primary); }
div[data-testid="stMetric"] { background: var(--pp-card); border: 1px solid var(--pp-border); border-radius: 12px; padding: .6rem .8rem; }
</style>
"""
