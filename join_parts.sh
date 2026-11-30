#!/bin/bash
# Склеивает большие файлы, разрезанные на части по 90 МБ (ограничение GitHub 100 МБ на файл)
set -e
cd "$(dirname "$0")"
cat parts/robot_butterfly_1440p.mp4.part* > robot_butterfly_1440p.mp4
cat parts/wings.npz.part* > assets/wings.npz
cat parts/robot_butterfly_instagram_4k_9x16.mp4.part* > robot_butterfly_instagram_4k_9x16.mp4
sha256sum -c parts/SHA256SUMS
