"""Multi-view LM+SDF fit 3D hlavy a mimiky (`avatar_one.sdk.fit.head`) – vlastník `avatar-head` (+ pomoc `avatar3`/`avatar4`).

Nahrazuje starý problematický kód čistým multi-view řešičem nad sdíleným `HeadPoseTrack`
a kamerou (`cam_fx/fy/cx/cy`), s ověřenými C2 jádry (lebka, 41-fázová banka víček 7288,
`BrowBank`, 3D ústa s přímým `a*` SDF a RT deformerem) -> `HeadBank/1`.
"""
