# PyInstaller spec for OrionAgent — produces a single-file Windows exe.
# Build with:  pyinstaller --noconfirm orionagent.spec

block_cipher = None

a = Analysis(
    ['main.py'],
    pathex=[],
    binaries=[],
    datas=[],
    hiddenimports=['prompt_toolkit', 'rich'],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        'tkinter', 'matplotlib', 'numpy', 'pandas', 'scipy',
        'PIL', 'pytest', 'unittest',
    ],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)
pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name='OrionAgent',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,          # UPX often triggers antivirus false positives
    upx_exclude=[],
    runtime_tmpdir=None,
    console=True,       # REQUIRED: the TUI needs a real terminal
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
