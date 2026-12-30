"""Windows desktop launcher. Reconstruction runs in a separate process."""
from pathlib import Path
import os
import subprocess
import sys
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from datetime import datetime
import json

BASE = Path(__file__).resolve().parent


def main():
    os.chdir(BASE)
    app = tk.Tk()
    app.title('Reconstruction Studio')
    app.geometry('760x550')
    app.minsize(630,510)
    box = ttk.Frame(app,padding=24)
    box.pack(fill='both',expand=True)
    box.columnconfigure(1,weight=1)
    source = tk.StringVar()
    mode = tk.StringVar(value='hybrid')
    scale = tk.StringVar(value='none')
    count = tk.StringVar(value='8')
    length = tk.StringVar()
    status = tk.StringVar(value='Choose a photo folder or video to begin.')
    def choose(video):
        value = filedialog.askopenfilename() if video else filedialog.askdirectory()
        if value:
            source.set(value)
    ttk.Label(box,text='Reconstruction Studio',font=('Segoe UI',20,'bold')).grid(row=0,columnspan=4,sticky='w')
    ttk.Label(box,text='Local CPU processing   /   RGB images or video').grid(row=1,columnspan=4,sticky='w',pady=(0,18))
    for row,text in enumerate(['Input','Method','Frames','Scale source','Length (m)'],2):
        ttk.Label(box,text=text).grid(row=row,column=0,padx=(0,15),pady=8,sticky='w')
    ttk.Entry(box,textvariable=source).grid(row=2,column=1,sticky='ew')
    ttk.Button(box,text='Photos',command=lambda:choose(False)).grid(row=2,column=2)
    ttk.Button(box,text='Video',command=lambda:choose(True)).grid(row=2,column=3)
    for row,var,values in [(3,mode,['hybrid','dense','sfm','learned','orbit']),(5,scale,['none','baseline','marker'])]:
        ttk.Combobox(box,textvariable=var,values=values,state='readonly').grid(row=row,column=1,sticky='ew')
    ttk.Spinbox(box,from_=3,to=40,textvariable=count).grid(row=4,column=1,sticky='ew')
    ttk.Entry(box,textvariable=length).grid(row=6,column=1,sticky='ew')
    ttk.Label(box,text='Orbit uses all calibrated views in Teddy-Orbit or dinoSparseRing. Leave scale at none. Other modes accept camera distance or marker side in metres.',
              wraplength=560).grid(row=7,columnspan=4,sticky='w',pady=5)
    progress = ttk.Progressbar(box,mode='indeterminate')
    progress.grid(row=9,columnspan=4,sticky='ew',pady=12)
    ttk.Label(box,textvariable=status,wraplength=560).grid(row=10,columnspan=4,sticky='w')
    def start():
        try:
            n = int(count.get())
            val = float(length.get()) if scale.get()!='none' else 0
            if not source.get() or not Path(source.get()).exists() or not 3<=n<=40:
                raise ValueError('Select an existing input and 3 to 40 frames.')
            if scale.get()!='none' and not 0<val<float('inf'):
                raise ValueError('Enter a positive length in metres.')
            if scale.get()=='marker' and mode.get()=='learned':
                raise ValueError('Marker detection requires a COLMAP-based mode.')
            dest = BASE/'runs'/datetime.now().strftime('capture-%Y%m%d-%H%M%S-%f')
            dest.parent.mkdir(exist_ok=True)
            log = dest.with_suffix('.log')
            args = [sys.executable,'-u','workflow.py',source.get(),str(dest),'--mode',mode.get(),
                    '--reference',scale.get(),'--length',str(val),'--count',str(n)]
            with log.open('w') as stream:
                proc = subprocess.Popen(args,stdout=stream,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
        except (ValueError,OSError) as exc:
            messagebox.showerror('Cannot start',str(exc))
            return
        go.configure(state='disabled')
        view.configure(state='disabled')
        files.configure(state='normal',command=lambda:os.startfile(str(dest if dest.exists() else dest.parent)))
        progress.start()
        def poll():
            lines = log.read_text(errors='replace').splitlines()
            if proc.poll() is None:
                status.set(lines[-1][:140] if lines else 'Starting reconstruction…')
                app.after(1200,poll)
                return
            progress.stop()
            go.configure(state='normal')
            if proc.returncode:
                status.set((lines[-1] if lines else 'Run failed')+' · '+log.name)
                view.configure(text='View log',state='normal',command=lambda:os.startfile(str(log)))
                return
            result = dest/'result'
            data = json.loads((result/'stats.json').read_text())
            status.set(f"Saved {data['points']:,} points · {data['units']} · {dest.name}")
            view.configure(text='View 3D',state='normal',command=lambda:os.startfile(str(result/'view.html')))
        poll()
    go = ttk.Button(box,text='Reconstruct',command=start)
    go.grid(row=8,column=0,sticky='w',pady=10)
    view = ttk.Button(box,text='View 3D',state='disabled')
    view.grid(row=8,column=1,sticky='w')
    files = ttk.Button(box,text='Open folder',state='disabled')
    files.grid(row=8,column=2,columnspan=2)
    app.mainloop()


if __name__=='__main__':
    main()
