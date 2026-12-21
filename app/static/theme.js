"use strict";

// Apply before the stylesheet loads to avoid flashing the wrong theme.
(() => {
  const key = "fie-theme";
  const system = matchMedia("(prefers-color-scheme: dark)");
  const valid = value => value === "dark" || value === "light";
  let preference = null;
  try {
    const saved = localStorage.getItem(key);
    if (valid(saved)) preference = saved;
  } catch { /* The current session still works if browser storage is blocked. */ }

  function apply() {
    const theme = preference || (system.matches ? "dark" : "light");
    document.documentElement.dataset.theme = theme;
    const toggle = document.querySelector("#theme-toggle");
    if (toggle) {
      const label = theme === "dark" ? "Switch to light theme" : "Switch to dark theme";
      toggle.setAttribute("aria-label", label);
      toggle.setAttribute("aria-pressed", String(theme === "dark"));
      toggle.title = label;
    }
  }

  apply();
  system.addEventListener("change", () => { if (!preference) apply(); });
  window.addEventListener("storage", event => {
    if (event.key !== key && event.key !== null) return;
    preference = valid(event.newValue) ? event.newValue : null;
    apply();
  });
  document.addEventListener("DOMContentLoaded", () => {
    apply();
    document.querySelector("#theme-toggle").addEventListener("click", () => {
      preference = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
      try { localStorage.setItem(key, preference); } catch { /* Keep the session choice. */ }
      apply();
    });
  });
})();
