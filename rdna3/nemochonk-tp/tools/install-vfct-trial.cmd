@echo off
setlocal
title Nemochonk - AMDGPU VFCT trial for 7.0.0-48
echo This stages the driver on nemochonk for the NEXT boot. No reboot.
echo Enter the server sudo password only when SSH prompts you.
echo If another installer is open, close this window instead.
"%SystemRoot%\System32\OpenSSH\ssh.exe" -tt -o ConnectTimeout=8 -o BatchMode=yes -o StrictHostKeyChecking=yes decode@192.168.178.65 "set -e; cd ~/AI/vfct-20261228; sudo /usr/bin/bash -c 'set -euo pipefail; umask 077; t=$(mktemp -d /run/vfct-trial.XXXXXXXX); cp trial.sh $t/trial.sh; cd $t; echo 8112e7194348f7c4ac44357e4c3c2f4e33a4d213b2aa1d1325d9c9982006c3e1\ \ trial.sh | sha256sum -c -; exec > >(tee -a /var/log/vfct-install-20261229.log >(logger -t vfct-install)) 2>&1; date -u; bash -x ./trial.sh install; test $(modinfo -F srcversion amdgpu) = F7075501F3E1157C040AC50; echo VFCT-STAGED-OK'"
set "result=%ERRORLEVEL%"
if "%result%"=="0" (
    echo Driver staged. Check for VFCT-STAGED-OK above. No automatic reboot.
) else (
    echo Installation did not complete successfully. Do not reboot for this change.
    echo Keep the last error visible. See the log if present at /var/log/vfct-install-20261229.log
)
pause
exit /b %result%
