#!/bin/bash
# The 6 task photos through the whole reader (as 2_RUN_EXAMPLES.bat) -> kit/output/<photo>_<time>/
cd "$(dirname "$0")"
[ -x venv/bin/python ] || { echo "Run ./setup_linux.sh first."; exit 1; }
[ -f example_photos/task1_mentor_photo.jpg ] || { echo "Example photos missing: see kit/README.md"; exit 1; }
E=example_photos
venv/bin/python run.py $E/task1_drive_SeQuentPleaseNEO.jpg "Braun, DCB, 2.75mm, 30mm"
venv/bin/python run.py $E/task1_mentor_photo.jpg "Braun, DCB, 2.75mm, 30mm"
venv/bin/python run.py $E/task2_drive_Chroma.jpg "Chroma, 2.75 , 33"
venv/bin/python run.py $E/task3_shelf_K04.png "essential pro 3 x 40" --webcam
venv/bin/python run.py $E/task3_shelf_K10.png "angiolite 4 x 19" --webcam
venv/bin/python run.py $E/task3_shelf_K10.png "angiolite 4 x 29" --webcam
echo "Done. One folder per run in kit/output"
