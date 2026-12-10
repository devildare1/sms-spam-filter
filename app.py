"""Paste an SMS and decide whether to store or discard it locally."""
import argparse
from contextlib import closing
from pathlib import Path
import sqlite3
import tkinter as tk
from tkinter import messagebox, ttk

import joblib

from experiment import ROOT, explain


def store_message(database, message):
    database.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(database)) as conn, conn:
        conn.execute("""CREATE TABLE IF NOT EXISTS saved_spam (
            id INTEGER PRIMARY KEY, message TEXT NOT NULL,
            saved_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        )""")
        conn.execute("INSERT INTO saved_spam (message) VALUES (?)", (message,))


def score_message(bundle, message):
    return bool(bundle["model"].predict([message])[0]), explain(bundle["linear"], message)


def run(bundle, database):
    root = tk.Tk()
    root.title("SMS Spam Filter")
    root.geometry("740x620")
    root.minsize(540, 540)
    frame = ttk.Frame(root, padding=24)
    frame.pack(expand=True, fill="both")
    ttk.Label(frame, text="SMS Spam Filter", font=("Helvetica", 24, "bold")).pack(anchor="w")
    ttk.Label(frame, text="Paste a message to check it for spam.").pack(anchor="w", pady=(8, 12))
    editor = tk.Text(frame, height=7, wrap="word", padx=9, pady=8, undo=True)
    editor.pack(fill="x")
    editor.focus_set()
    actions = ttk.Frame(frame)
    actions.pack(fill="x", pady=12)
    status = tk.StringVar()
    ttk.Label(frame, textvariable=status, font=("Helvetica", 15, "bold")).pack(anchor="w", pady=(4, 8))
    details = tk.Text(frame, height=10, wrap="word", padx=9, pady=8, state="disabled")
    details.pack(fill="both", expand=True)
    classified_spam = None

    def set_details(value):
        details.configure(state="normal")
        details.delete("1.0", "end")
        details.insert("1.0", value)
        details.configure(state="disabled")

    def invalidate():
        nonlocal classified_spam
        classified_spam = None
        save.configure(state="disabled")
        discard.configure(state="disabled")
        status.set("")
        set_details("")

    def on_edit(_event):
        if editor.edit_modified():
            if classified_spam != editor.get("1.0", "end-1c"):
                invalidate()
            editor.edit_modified(False)

    def classify():
        nonlocal classified_spam
        invalidate()
        message = editor.get("1.0", "end-1c")
        if not message.strip():
            status.set("Enter a message first.")
            return
        spam, reason = score_message(bundle, message)
        status.set("Likely spam" if spam else "Likely legitimate")
        explanation_type = "Model" if bundle["name"] == bundle["linear_name"] else "Companion model"
        lines = [f'Classifier: {bundle["name"]}', f'{explanation_type}: {bundle["linear_name"]}',
                 f'Intercept {reason["intercept"]:+.4f} · Decision score {reason["decision_score"]:+.4f}',
                 "", "Largest contributions (positive moves toward spam)"]
        lines.extend(f"{term}  {value:+.4f}" for term, value in reason["contributions"][:8])
        if not reason["contributions"]:
            lines.append("No matching features.")
        set_details("\n".join(lines))
        if spam:
            classified_spam = message
            save.configure(state="normal")
            discard.configure(state="normal")

    def resolve(keep):
        if classified_spam is None or editor.get("1.0", "end-1c") != classified_spam:
            return
        if keep:
            try:
                store_message(database, classified_spam)
            except (OSError, sqlite3.Error) as error:
                messagebox.showerror("Could not save the message", str(error), parent=root)
                return
        editor.delete("1.0", "end")
        editor.edit_modified(False)
        invalidate()
        status.set("Saved to the local spam archive." if keep else "Discarded from this app.")

    def view_archive():
        if not database.exists():
            messagebox.showinfo("Spam archive", "There are no saved messages.", parent=root)
            return
        try:
            with closing(sqlite3.connect(database)) as conn:
                records = conn.execute("SELECT saved_at, message FROM saved_spam ORDER BY id DESC").fetchall()
        except sqlite3.Error as error:
            messagebox.showerror("Could not open the archive", str(error), parent=root)
            return
        window = tk.Toplevel(root)
        window.title("Saved spam")
        listing = tk.Text(window, wrap="word", padx=12, pady=12)
        listing.pack(expand=True, fill="both")
        listing.insert("1.0", "\n\n".join(f"{date} UTC\n{message}" for date, message in records))
        listing.configure(state="disabled")

    ttk.Button(actions, text="Check message", command=classify).pack(side="left")
    save = ttk.Button(actions, text="Save spam", command=lambda: resolve(True), state="disabled")
    save.pack(side="left", padx=4)
    discard = ttk.Button(actions, text="Discard", command=lambda: resolve(False), state="disabled")
    discard.pack(side="left")
    ttk.Button(actions, text="View archive", command=view_archive).pack(side="right")
    editor.bind("<<Modified>>", on_edit)
    root.mainloop()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=ROOT / "results" / "classifier.joblib")
    parser.add_argument("--archive", type=Path, default=ROOT / "local" / "spam.sqlite3")
    args = parser.parse_args()
    run(joblib.load(args.model), args.archive)
