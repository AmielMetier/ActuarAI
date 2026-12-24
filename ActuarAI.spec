# Build : pyinstaller --clean --noconfirm ActuarAI.spec
from PyInstaller.building import splash_templates

# barre qui defile sur l'ecran de demarrage pendant l'ouverture de l'executable
splash_templates.pack_widgets += """
.root.canvas create rectangle 36 164 424 170 -fill #24506f -outline ""
.root.canvas create rectangle 36 164 36 170 -fill #4fb3cf -outline "" -tag barre
set pos 0
proc defiler {} {
    global pos
    set pos [expr {($pos + 5) % 488}]
    .root.canvas coords barre [expr {36 + max(0, $pos - 100)}] 164 [expr {36 + min(388, $pos)}] 170
    after 30 defiler
}
defiler
"""

a = Analysis(
    ["app.py"],
    datas=[("data/TGH-TGF-05.xlsx", "data"), ("data/icone.ico", "data")],
    hiddenimports=[
        "sklearn.utils._typedefs",
        "sklearn.neighbors._partition_nodes",
        "sklearn.utils._cython_blas",
    ],
    excludes=["PyQt5", "PyQt6", "PySide6", "IPython", "notebook", "pytest"],
)
pyz = PYZ(a.pure)
splash = Splash("data/demarrage.png", binaries=a.binaries, datas=a.datas, always_on_top=False)
exe = EXE(
    pyz,
    a.scripts,
    splash,
    splash.binaries,
    a.binaries,
    a.datas,
    name="ActuarAI",
    icon="data/icone.ico",
    console=False,
    upx=False,
)
