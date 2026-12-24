# Version Mac : pyinstaller --clean --noconfirm mac/ActuarAI_mac.spec
# (PyInstaller ne gere pas l'ecran de demarrage sur Mac)
a = Analysis(
    ["../app.py"],
    datas=[("../data/TGH-TGF-05.xlsx", "data"), ("../data/icone.ico", "data")],
    excludes=["PyQt5", "PyQt6", "PySide6", "IPython", "notebook", "pytest"],
)
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, exclude_binaries=True, name="ActuarAI", console=False, target_arch="arm64")
dossier = COLLECT(exe, a.binaries, a.datas, name="ActuarAI")
app = BUNDLE(
    dossier,
    name="ActuarAI.app",
    icon="../data/icone.ico",
    bundle_identifier="fr.actuarai.app",
    info_plist={"NSHighResolutionCapable": True},
)
