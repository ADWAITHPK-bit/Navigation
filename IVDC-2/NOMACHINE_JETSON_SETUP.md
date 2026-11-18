# NoMachine on Jetson Xavier NX (headless setup)

This guide records the setup for accessing the Jetson Xavier NX desktop from a Windows laptop when no monitor is available.

## Important: the evaluation is a license file

NoMachine Personal Edition v10 is not a permanently free server edition. NoMachine currently offers a **14-day evaluation license** for the server software. The NoMachine client/player is free.

After generating an evaluation, the website may show a **Download** link for the subscription/license. Download the `.lic` file (for example, a file named like `LE11X00848.lic`). The name `LE11X00848` is not itself the license contents or a code to paste into the key box. The `.lic` file is what the Jetson must receive. NoMachine also emails the license file. [NoMachine evaluation instructions](https://kb.nomachine.com/AR10K00713)

The evaluation must be generated from a NoMachine account. The manager should sign into their own account and go to **User Area → Software → Evaluations**, choose **NoMachine Personal Edition**, then generate the evaluation. If no license appears in the table, check the email inbox and spam folder for NoMachine's message. If it is still missing, contact NoMachine support from that account.

## 1. Install the Windows client

1. Download NoMachine for Windows from the [official download page](https://download.nomachine.com/personal-edition/).
2. Check **Settings → System → About → System type** on the laptop, then choose the matching Windows package. Most current laptops use **64-bit (x64)**.
3. Install it. NoMachine's website account is for obtaining the evaluation; the Jetson login later uses the Jetson's Linux username and password.

## 2. Connect to the Jetson over USB-C for setup

Connect the Jetson's USB-C device/USB data port to the laptop. In Windows PowerShell, connect to the Jetson's USB network address:

```powershell
ssh ivdc@192.168.55.1
```

Enter the Jetson account password when prompted. On the Jetson, confirm its architecture and OS:

```bash
uname -m
cat /etc/nv_tegra_release
```

For this Xavier NX, the expected architecture is `aarch64`, so download the **Linux ARM 64-bit (arm64) DEB** package from the [NoMachine ARM download page](https://download.nomachine.com/download/?distro=arm&id=45&platform=linux). Do not install the Windows x64 package on the Jetson. NoMachine lists the ARM64 DEB for Ubuntu/Debian and specifically includes Jetson devices. [NoMachine ARM downloads](https://download.nomachine.com/download/?distro=arm&id=45&platform=linux)

## 3. Copy and install the Jetson package

In Windows PowerShell, copy the downloaded ARM64 `.deb` to the Jetson. Adjust the filename if the downloaded version differs:

```powershell
scp "$env:USERPROFILE\Downloads\nomachine-personal-edition_10.2.3_1_arm64.deb" ivdc@192.168.55.1:/home/ivdc/
```

Then, in the Jetson SSH session, install it:

```bash
sudo dpkg -i ~/nomachine-personal-edition_10.2.3_1_arm64.deb
```

If the website gives a different version, replace the filename in both commands with the exact downloaded filename. The Jetson needs internet access for online license validation. Confirm the server is running:

```bash
sudo /etc/NX/nxserver --status
```

## 4. Copy and activate the evaluation license

In Windows PowerShell, copy the downloaded `.lic` file to the Jetson. Replace the example filename with the actual downloaded filename:

```powershell
scp "$env:USERPROFILE\Downloads\LE11X00848.lic" ivdc@192.168.55.1:/home/ivdc/
```

In the Jetson SSH session, install the **file path** (not the subscription ID/key text):

```bash
sudo /etc/NX/nxserver --subscriptionset /home/ivdc/LE11X00848.lic
```

Verify activation:

```bash
sudo /etc/NX/nxserver --subscriptioninfo
```

Successful activation reports that the subscription was updated and shows its expiry. The command-line method and status check are documented by NoMachine. [Install/check a NoMachine license](https://kb.nomachine.com/DT07X00329)

If the file is actually named `LE11X00848` without `.lic`, check its real name first:

```bash
ls -l ~/LE11X00848*
```

Use the filename that `ls` prints in the `--subscriptionset` command. Do not paste the `.lic` file's contents into a terminal command or share the license file publicly.

## 5. Connect from Windows

Keep the laptop and Jetson on the same network, or keep USB-C connected for the USB network connection. On the Jetson, find its IP addresses:

```bash
hostname -I
```

Use the Jetson's current Wi-Fi IP when both devices are on the same Wi-Fi/hotspot. The USB-C network address used in this setup is `192.168.55.1`; it works only while the USB network link is connected. IP addresses can change after reconnecting to Wi-Fi.

In NoMachine on Windows:

1. Choose **Add** and create a connection to the Jetson's IP address.
2. Use the **NX** protocol and port **4000** (the default NoMachine server port).
3. Connect, then choose **Login as a system user**.
4. Enter username `ivdc` and the Jetson's Linux account password.

The NoMachine account used to download the evaluation is not the login for the Jetson desktop.

## No monitor / black screen

Linux NoMachine can create its own display for a headless machine, provided a desktop environment is installed. [NoMachine headless Linux guidance](https://kb.nomachine.com/AR03P00973)

If a connection opens to a black screen, first confirm the Jetson is still reachable by SSH and that NoMachine reports enabled services. Avoid stopping the display manager as a first troubleshooting step; it stops the Jetson's graphical login and can interrupt the remote session. Consult NoMachine's [headless troubleshooting article](https://kb.nomachine.com/AR03P00973) before changing display services.

## Troubleshooting quick checks

On the Jetson:

```bash
nmcli device status
hostname -I
sudo /etc/NX/nxserver --status
sudo /etc/NX/nxserver --subscriptioninfo
```

- If Wi-Fi says `disconnected`, connect the Jetson to the same Wi-Fi/hotspot as the laptop, or retain USB-C and use `192.168.55.1`.
- If the IP changed, update the saved NoMachine connection to the new IP.
- If activation says no subscription is installed, check that the correct `.lic` file was copied and that the Jetson has internet access for online evaluation validation.
- If the generated evaluation/license is absent from the account, check the account email and spam folder; the website's evaluation flow provides a license download as well as sending it by email.
- A NoMachine server evaluation is temporary. It expires after 14 days unless NoMachine grants an extension or a valid subscription is obtained. [Evaluation FAQ](https://kb.nomachine.com/AR10K00713)
