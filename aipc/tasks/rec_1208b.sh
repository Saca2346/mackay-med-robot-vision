#!/bin/bash
# 8 Dec 2026 (owner): process video with the behind-the-screen log and time stamps, only the green box (live_window_1208b.py).
# narration. Virtual screen Xvfb :93 (1920x1080), ffmpeg x11grab at 15 fps, real speed. Output: live1208b.mp4.
cd ~/Downloads/claude_offline_20261101/aipc_20261104/tasks
export DISPLAY=:93
Xvfb :93 -screen 0 1920x1080x24 -nolisten tcp -nocursor > xvfb_1208b.log 2>&1 &
XPID=$!
sleep 2
xsetroot -solid "#1D1E22"
ffmpeg -y -f x11grab -video_size 1920x1080 -framerate 15 -i :93 -c:v libx264 -preset veryfast -crf 21 \
  -pix_fmt yuv420p live1208b.mp4 > ffmpeg_1208b.log 2>&1 &
FPID=$!
sleep 1
export OCR_ALGO=HEURISTIC
PYTHONPATH=../pylib ~/trse_venv/bin/python live_window_1208b.py > live1208b.log 2>&1
sleep 1
kill -INT $FPID; wait $FPID
kill $XPID
echo "REC_1208B_DONE $(ls -l live1208b.mp4)"
