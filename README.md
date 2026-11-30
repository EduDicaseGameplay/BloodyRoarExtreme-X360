# Bloody Roar Extreme on Xbox 360

This is my native port of Bloody Roar Extreme (original Xbox, USA version) for RGH/JTAG Xbox 360 consoles.

It's not an emulator and it's not backward compatibility. The game's code gets translated on a PC and compiled for the 360's CPU, so you end up with a real `default.xex`, built from your own copy of the game.

**No game here.** No game files, no prebuilt XEX, no SDK. You need your own game and you need to install the tools yourself. The XEX and the converted movies contain game data, so please don't share them.

## Where it stands

- Fights run at the correct speed. In the heaviest fight I tested (Freeway), it now shows around 27-28 fps, up from about 20.
- The intro and movies play through my own player, with picture and sound in sync.
- Adjustable gamma, because the picture looks darker on a TV.
- Floor reflections on the stages work.
- I tested it on a real console, playing the game. I haven't tested every character's ending though.
- A Portuguese translation is planned for the next update.

## Extra controls

| Button | What it does |
|---|---|
| Back | Changes gamma (1.45, 1.00, 1.15, 1.30) |
| Right stick click | Changes the frame skip mode during fights (2 is the default) |
| Left stick click | Debug capture to the `dump` folder, only when there's a `captura.txt` file in the game folder. The screen freezes for about 40 seconds, then comes back |
| Back + Start for 2 seconds | Back to the dashboard |

## What you need

- Xbox 360 with RGH or JTAG
- Your own copy of the game, USA version, extracted (`default.xbe` SHA-1: `e58541178170e32ba71babce2c9ccf905bdb4db4`)
- Visual Studio 2010
- Xbox 360 SDK 2.0.21256, with the `XEDK` variable set
- Visual Studio 2022 Build Tools, with C++ and CMake
- Git, Python 3 with `numpy`, and `ffmpeg`

## Building

Put your XBE at `pc-recomp\assets\default.xbe` and open the **VS 2022 Developer Command Prompt** in the project folder.

First the tools and the game's translation:

```
cmake -S x360/tools -B x360/tools/build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build x360/tools/build
cd pc-recomp
..\x360\tools\build\xbe_recomp.exe config/game.toml --xdk sdk/xdk
cd ..
xcopy /E /I /Y pc-recomp\generated\game pc-recomp\generated\game_orig
python x360\tools\regs_build.py --x87
```

Then the runtime and the XEX:

```
powershell -ExecutionPolicy Bypass -File x360\build_runtime.ps1
powershell -ExecutionPolicy Bypass -File x360\build_xex.ps1
```

You'll find it at `x360\build\default.xex`.

`regs_build.py` also runs the speed passes on the translated code (`x360\tools\*_local.py` and `rdata_const.py`). If you change which game functions the runtime replaces, run `x360\tools\hooks_list.ps1` after building the runtime, then `regs_build.py` again.

## Movies

The game's original movie decoder is far too slow on the 360, so the movies get converted on the PC:

```
python x360\tools\convert_movies.py <path to ffmpeg> <your game's movie folder> movie360
```

It takes about 4 GB. Without that folder the game still works, it just skips the movies.

## Installing on the console

Copy these into your extracted game folder, where `chr`, `stg`, `media` and the rest are:

- `default.xex`
- the `movie360` folder

Launch it from Aurora, FreeStyle or XeXMenu. The log is saved as `bre360.log` in that same folder.

## Credits

This port started from the PC recompilation [BloodyRoarExtremeRecomp](https://github.com/bromurok/BloodyRoarExtremeRecomp) and the [XboxXBE-Recomp](https://github.com/TGP482/XboxXBE-Recomp) tool. Their licenses are in `pc-recomp`.

Bloody Roar belongs to its respective owners. This is a fan project with no connection to them.
