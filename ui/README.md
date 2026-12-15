# `ui/` – Nativní C++ GUI nad `ithaca-lib` (vlastník `avatar-head`)

Tenká nativní prezentační vrstva (3D viewport pro tělo + hlavu, výběr pasáží, live HUD kontur, RT přehrávač),
která čistě provolává sjednocené Python SDK (`avatar_one.sdk.workflow`) přes `ithaca-job-events/1`.
