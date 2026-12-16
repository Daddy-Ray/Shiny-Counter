# Shiny Counter

[中文使用说明](README.md)

Shiny Counter watches your local OBS Studio sources and counts encounters, egg hatches and gift Pokémon during a shiny hunt. You play the game and check for shinies yourself. Each hunt can use one to six sources.

## Start your first hunt

1. Download the Windows x64 ZIP from [GitHub Releases](https://github.com/Daddy-Ray/Shiny-Counter/releases). Extract the entire archive to a new writable folder. Keep `_internal` beside `ShinyDesktop.exe` and double-click the EXE. The portable build includes Python.
2. A fresh installation opens in English. If you copy an older `data.json` into the folder before first launch and there is no `language.txt`, the app opens in Chinese. Select **English** or **简体中文** in the top bar, confirm, then close and reopen Shiny Counter. Your choice is saved in `language.txt`. Switching languages changes the interface and Pokémon names shown by the app. Your game, hunt names and OBS source names stay as they are.
3. In OBS, add a separate **Window Capture** or **Video Capture Device** source for each screen. Give each source a unique name. Under **Tools → WebSocket Server Settings**, enable the server and check its port and password. Shiny Counter uses obs-websocket 5 on the same PC.
4. In Shiny Counter, select **⚙ OBS**, enter the same port and password, then select **Connect and refresh sources**. You can optionally save the connection with Windows encryption.
5. Select **＋ New hunt**. Choose your game, hunting method and number of screens. Pick a hunt name that differs from every OBS source and group name. A matching group name can prevent the counter from creating its text source.
6. Choose a source for each screen. Calibrate in a bright scene. Frame the whole game image, including menus and text boxes, and exclude black borders. Recalibrate after changing the capture layout.
7. Enter each screen’s starting count. If you only know the total, enter it on the first screen and leave the others at zero. Select **Save hunt**, return to normal gameplay and start counting before the next encounter.

OBS displays the combined count in a text source named after the hunt. Adjust its position and font in OBS. Check the first few counts manually. If the text source fails to appear, check the active scene and try a unique hunt name.

## Count one species

The 13 supported wild encounter options across Generations I–VIII count all wild Pokémon by default. To filter by name, choose **Target only** when creating or editing a hunt.

1. Wait until the target’s full name appears on the **first source**, then select **Capture name**.
2. Ruby, Sapphire and Emerald open a magnified view directly. In other supported games, draw a loose box around the name and select **Zoom in**.
3. Draw a tight box around the full opponent name. Exclude the gender symbol, level and HP bar. Select **Use name**, check the preview and select **Save hunt**.

All sources share that image template. Keep the game language, font and layout consistent across screens. Changing the interface language does not translate the template. If you change the game language, crop or scale, check calibration and capture a fresh template. Similar lettering and blurry images can affect counts.

Combined modes cannot distinguish a wild encounter from a stationary battle that uses the same screen. Both may count when the name matches. Separate special modes, eggs and gifts use their own counting rules.

## Controls and progress

Select a hunt while the counter window has focus.

| Key | Action |
| --- | --- |
| F6 | Start or pause |
| F7 | Subtract one round |
| F8 | Add one round |

Expand a hunt to correct individual screens. Hunts can run together on different sources. Pause the current hunt before reusing its source. Progress saves locally. Reconnect to OBS and start the hunt to resume. To move a completed hunt to history, pause it and select **Finish hunt** from its menu.

## Game-specific tips

- **Ruby, Sapphire and Emerald** support wild encounters, eggs and gifts. **FireRed and LeafGreen** support wild encounters and gifts. Open the received Pokémon’s summary for gift hunts. Crop GBA footage to the full 3∶2 game area. For dual-screen games in Generations IV–VII, capture the top screen separately where possible.
- **Generation V dark grass** counts one Pokémon for a single battle and two for a double. Enter total rounds and the number of doubles per screen. Ten rounds including three doubles display 13 Pokémon. Older hunts may need past doubles entered manually.
- **Generation VI hordes** count five Pokémon per round. Enter rounds, so 20 rounds display 100 Pokémon.
- **Sword and Shield** Max Raid Battles count when the boss appears, win or lose. Start before the red and white lobby and keep the whole screen visible. Check the current raid manually if you restart mid-raid. For eggs, start before the first crack. The golden hatch scene triggers the count, so you can skip the result dialogue.

### Experimental modes

| Games | When to count |
| --- | --- |
| Brilliant Diamond and Shining Pearl | Wild, fishing, Poké Radar, Grand Underground and stationary battles count when the command menu appears. Shaking grass alone does not count. Trainer battles may count. |
| Brilliant Diamond and Shining Pearl starters | Start before opening the briefcase. Hold the circular preview for about a second. The first battle’s command menu triggers the count. |
| Brilliant Diamond and Shining Pearl gifts | Open the first summary page after receiving the Pokémon. |
| Virtual Console Red, Green, Blue, Yellow, Gold, Silver and Crystal | Wild, fishing and stationary encounters count when the trainer’s back and party icons appear together. Generation II also supports Headbutt. |
| Virtual Console starters and gifts | Open the first stats page after receiving the Pokémon. In Generation II, use the pink tab. |
| Brilliant Diamond, Shining Pearl and Generation II Virtual Console eggs | Leave the hatch result dialogue visible for about a second. |

For Virtual Console, crop to the full 160 × 144 game area. Exclude the border and lower screen. Summary checks can count another party member or a repeated visit. Keep the intended page visible for about a second. Generation I tracks attempts only. Existing Legends: Arceus hunts remain editable, but the game is unavailable for new hunts.

## Upgrade and protect your data

Close the old app and back up its entire folder. Extract the new ZIP separately. Copy `data.json` and `calibration-v2.json` from the old folder beside the new EXE. If you only have `calibration.json`, copy that instead of the newer calibration file. Reconnect to OBS and check your hunts and crops before resuming. Run one version at a time.

Existing Chinese hunts can keep their original names. The English interface does not add recognition for new game languages. Recognition depends on the captured game image. Check your setup with a few known encounters, especially when using an older template.

The app connects to `127.0.0.1`. Saved connection details are encrypted by Windows in `obs.dat`. Hunts, calibration, logs and exports stay on your PC. Custom image selections can be included in saved hunts and exports. Removing a history entry leaves separate logs intact. Share the original release ZIP to avoid sharing personal data.

## Run from source

From the repository root on Windows x64, use Python with Tk and run these commands in PowerShell.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-build.txt
.\.venv\Scripts\python.exe src/launch.py
```

Append `--selftest` to the last command for a simulated OBS test. Running `.\.venv\Scripts\python.exe build.py` regenerates the portable build, ZIP and SHA-256 file under `dist` and tests an extracted copy. Keep personal hunts outside the build directory.

## Credits

See `licenses/Artwork.txt` in the portable build or `assets/credits.txt` in the source tree. Pokémon names, artwork and game imagery belong to their respective rights holders. Shiny Counter is an unofficial fan project.
