
import threading
import webbrowser
import tkinter.messagebox as messagebox
import re

import customtkinter as ctk
import paramiko
import requests

DEFAULT_HOST = "172.20.10.2"
PROJECT = "~/edge-ai-project"


class EdgeSenseControl(ctk.CTk):
    def __init__(self):
        super().__init__()

        self.title("EdgeSense Control Center")
        self.geometry("850x650")
        self.minsize(760, 580)

        ctk.set_appearance_mode("System")
        ctk.set_default_color_theme("blue")

        self.ssh = None
        self.busy = False

        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(4, weight=1)

        # HEADER
        header = ctk.CTkFrame(self, corner_radius=14)
        header.grid(row=0, column=0, padx=16, pady=12, sticky="ew")

        ctk.CTkLabel(
            header, text="EdgeSense",
            font=ctk.CTkFont(size=27, weight="bold")
        ).pack(anchor="w", padx=16, pady=(12, 0))

        ctk.CTkLabel(
            header, text="Raspberry Pi Control Center",
            text_color="gray"
        ).pack(anchor="w", padx=16, pady=(0, 12))

        self.connection_label = ctk.CTkLabel(
            header, text="● Disconnected",
            text_color="#D97706"
        )
        self.connection_label.pack(anchor="e", padx=16, pady=(0, 8))

        # CONNECTION SETTINGS
        conn = ctk.CTkFrame(self, corner_radius=14)
        conn.grid(row=1, column=0, padx=16, pady=6, sticky="ew")
        conn.grid_columnconfigure((0, 1, 2, 3), weight=1)

        self.host = self.field(conn, "Pi IP address", DEFAULT_HOST, 0)
        self.username = self.field(conn, "SSH username", "iot", 1)
        self.port = self.field(conn, "SSH port", "22", 2)
        self.password = self.field(
            conn, "SSH password (not saved)", "", 3, show="*"
        )

        ctk.CTkButton(
            conn,
            text="Connect to Raspberry Pi",
            command=self.connect,
            height=38
        ).grid(
            row=2, column=0, columnspan=4,
            padx=10, pady=(2, 12), sticky="ew"
        )

        # PROJECT CONTROLS
        controls = ctk.CTkFrame(self, corner_radius=14)
        controls.grid(row=2, column=0, padx=16, pady=6, sticky="ew")

        for i in range(4):
            controls.grid_columnconfigure(i, weight=1)

        ctk.CTkButton(
            controls, text="▶ Start Project",
            fg_color="#15803D", command=self.start
        ).grid(row=0, column=0, padx=7, pady=12, sticky="ew")

        ctk.CTkButton(
            controls, text="■ Stop Project",
            fg_color="#B91C1C", command=self.stop
        ).grid(row=0, column=1, padx=7, pady=12, sticky="ew")

        ctk.CTkButton(
            controls, text="↗ Open Dashboard",
            fg_color="#1D4ED8", command=self.open_dashboard
        ).grid(row=0, column=2, padx=7, pady=12, sticky="ew")

        ctk.CTkButton(
            controls, text="↻ Refresh Status",
            fg_color="#6D28D9", command=self.refresh
        ).grid(row=0, column=3, padx=7, pady=12, sticky="ew")

        # STATUS
        status = ctk.CTkFrame(self, corner_radius=14)
        status.grid(row=3, column=0, padx=16, pady=6, sticky="ew")

        ctk.CTkLabel(
            status, text="System status",
            font=ctk.CTkFont(size=18, weight="bold")
        ).pack(anchor="w", padx=14, pady=(10, 4))

        self.status_text = ctk.CTkLabel(
            status,
            text="SSH: Not connected | MQTT: — | Receiver: — | Dashboard: —",
            anchor="w", justify="left"
        )
        self.status_text.pack(fill="x", padx=14, pady=4)

        self.sensor_text = ctk.CTkLabel(
            status,
            text="Latest sensor data: not loaded",
            anchor="w", justify="left", wraplength=790
        )
        self.sensor_text.pack(fill="x", padx=14, pady=(4, 12))

        # ACTIVITY LOG
        logs = ctk.CTkFrame(self, corner_radius=14)
        logs.grid(row=4, column=0, padx=16, pady=(6, 16), sticky="nsew")

        logs.grid_columnconfigure(0, weight=1)
        logs.grid_rowconfigure(1, weight=1)

        ctk.CTkLabel(
            logs, text="Activity log",
            font=ctk.CTkFont(size=16, weight="bold")
        ).grid(row=0, column=0, padx=12, pady=8, sticky="w")

        self.logbox = ctk.CTkTextbox(logs)
        self.logbox.grid(
            row=1, column=0, padx=10, pady=(0, 10), sticky="nsew"
        )

        self.log(
            "Ready. Your PC and Raspberry Pi must be on the same Wi-Fi network."
        )

        self.protocol("WM_DELETE_WINDOW", self.close)

    def field(self, parent, label, value, col, show=None):
        ctk.CTkLabel(
            parent, text=label, anchor="w"
        ).grid(row=0, column=col, padx=9, pady=(9, 2), sticky="ew")

        entry = ctk.CTkEntry(parent, show=show)
        entry.insert(0, value)

        entry.grid(
            row=1, column=col, padx=9, pady=(0, 8), sticky="ew"
        )

        return entry

    def log(self, text):
        self.after(
            0,
            lambda: (
                self.logbox.insert("end", text + "\n"),
                self.logbox.see("end")
            )
        )

    def background(self, fn):
        if self.busy:
            self.log("Please wait for the current operation to finish.")
            return

        self.busy = True

        def run():
            try:
                fn()
            except Exception as exc:
                error = str(exc)
                self.log("ERROR: " + error)
                self.after(
                    0,
                    lambda: messagebox.showerror("EdgeSense", error)
                )
            finally:
                self.busy = False

        threading.Thread(target=run, daemon=True).start()

    # SSH CONNECTION
    def connect(self):
        host = self.host.get().strip()
        username = self.username.get().strip()
        password = self.password.get()
        port = int(self.port.get().strip())

        def task():
            self.log("Connecting by SSH...")

            client = paramiko.SSHClient()
            client.load_system_host_keys()
            client.set_missing_host_key_policy(paramiko.AutoAddPolicy())

            client.connect(
                host,
                port=port,
                username=username,
                password=password or None,
                timeout=8,
                look_for_keys=True,
                allow_agent=True,
                auth_timeout=8
            )

            if self.ssh:
                self.ssh.close()

            self.ssh = client

            self.after(
                0,
                lambda: self.connection_label.configure(
                    text="● Connected",
                    text_color="#16A34A"
                )
            )

            self.log("SSH connected successfully.")
            self._refresh()

        self.background(task)

    def ssh_command(self, command, timeout=30):
        if not self.ssh:
            raise RuntimeError("Connect to the Raspberry Pi first.")

        _stdin, stdout, stderr = self.ssh.exec_command(
            command, timeout=timeout
        )

        out = stdout.read().decode(errors="replace").strip()
        err = stderr.read().decode(errors="replace").strip()

        code = stdout.channel.recv_exit_status()

        return code, out, err

    # START PROJECT
    def start(self):
        def task():
            self.log("Starting EdgeSense...")

            code, out, err = self.ssh_command(
                f"cd {PROJECT} && ./edgeai-control.sh start",
                timeout=60
            )

            if out:
                self.log(out)

            if err:
                self.log("Launcher: " + err)

            if code != 0:
                raise RuntimeError(
                    f"Start command failed with exit code {code}"
                )

            self.log("EdgeSense start operation completed.")
            self._refresh()

        self.background(task)

    # STOP PROJECT
    def stop(self):
        if not messagebox.askyesno(
            "Confirm stop",
            "Stop the EdgeSense receiver and dashboard?"
        ):
            return

        def task():
            self.log("Stopping EdgeSense...")

            code, out, err = self.ssh_command(
                f"cd {PROJECT} && ./edgeai-control.sh stop",
                timeout=60
            )

            if out:
                self.log(out)

            if err:
                self.log("Launcher: " + err)

            if code != 0:
                raise RuntimeError(
                    f"Stop command failed with exit code {code}"
                )

            self.log("EdgeSense stop operation completed.")
            self._refresh()

        self.background(task)

    # OPEN DASHBOARD
    def open_dashboard(self):
        host = self.host.get().strip() or DEFAULT_HOST
        url = f"http://{host}:5000"

        webbrowser.open(url)
        self.log("Opened " + url)

    # REFRESH
    def refresh(self):
        self.background(self._refresh)

    def _refresh(self):
        self.log("Checking Raspberry Pi service status...")

        code, out, err = self.ssh_command(
            f"cd {PROJECT} && ./edgeai-control.sh status",
            timeout=20
        )

        if code != 0:
            raise RuntimeError(
                "Could not retrieve launcher status: " + (err or out)
            )

        mqtt = "UNKNOWN"
        receiver = "UNKNOWN"
        dashboard = "UNKNOWN"

        for line in out.splitlines():
            line = line.strip()

            if line.startswith("MQTT:"):
                mqtt = line.split(":", 1)[1].strip()

            elif line.startswith("receiver:"):
                receiver = line.split(":", 1)[1].strip()

            elif line.startswith("dashboard:"):
                dashboard = line.split(":", 1)[1].strip()

        host = self.host.get().strip() or DEFAULT_HOST

        # DASHBOARD HEALTH CHECK
        try:
            health = requests.get(
                f"http://{host}:5000/health",
                timeout=3
            )

            api = "Reachable" if health.ok else "Not reachable"

        except requests.RequestException:
            api = "Not reachable"

        self.after(
            0,
            lambda: self.status_text.configure(
                text=(
                    f"SSH: Connected   |   MQTT: {mqtt}   |   "
                    f"Receiver: {receiver}   |   "
                    f"Dashboard: {dashboard}   |   API: {api}"
                )
            )
        )

        # LATEST SENSOR DATA
        try:
            response = requests.get(
                f"http://{host}:5000/api/status",
                timeout=5
            )

            response.raise_for_status()
            data = response.json()

            latest = None
            count = "unknown"

            if isinstance(data, dict):
                latest = (
                    data.get("latest")
                    or data.get("latest_reading")
                    or data.get("data")
                )

                count = data.get(
                    "sensor_count",
                    data.get("count", "unknown")
                )

            if isinstance(latest, list) and latest:
                latest = latest[-1]

            if isinstance(latest, dict):
                labels = [f"Records: {count}"]

                for key, label, unit in [
                    ("temperature_c", "Temperature", " °C"),
                    ("humidity_pct", "Humidity", " %"),
                    ("object_detected", "IR detected", ""),
                    ("ir_event_count", "IR events", ""),
                    ("rotation_count", "Rotations", ""),
                    ("button_press_count", "Button presses", ""),
                ]:
                    if key in latest:
                        labels.append(
                            f"{label}: {latest[key]}{unit}"
                        )

                sensor = "Latest sensor data: " + "   |   ".join(labels)

            else:
                sensor = (
                    f"API responded; sensor records: {count}. "
                    "Inspect API response for field layout."
                )

        except Exception as exc:
            sensor = f"Latest sensor data unavailable: {exc}"

        self.after(
            0,
            lambda: self.sensor_text.configure(text=sensor)
        )

        self.log("Status refreshed.")

    # CLOSE APPLICATION
    def close(self):
        if self.ssh:
            self.ssh.close()

        self.destroy()


if __name__ == "__main__":
    app = EdgeSenseControl()
    app.mainloop()
