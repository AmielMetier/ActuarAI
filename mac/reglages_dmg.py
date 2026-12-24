# Fenetre qui s'affiche quand on ouvre ActuarAI_Mac_M1.dmg (utilise par dmgbuild)
files = ["dist/ActuarAI.app"]
symlinks = {"Applications": "/Applications"}
background = "mac/fond.png"
window_rect = ((150, 150), (660, 500))
icon_size = 96
text_size = 13
icon_locations = {"ActuarAI.app": (180, 120), "Applications": (480, 120)}
