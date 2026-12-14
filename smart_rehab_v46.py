"""V46 desktop interface. Run beside the unchanged V45H dependencies."""
import tkinter as tk
from tkinter import ttk, messagebox
import threading, queue, csv, math, os, traceback
from datetime import datetime
from pathlib import Path
import knee_engine_v46 as engine

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)

class App:
    def __init__(self, root):
        self.root=root; self.frames=queue.Queue(1); self.keys=queue.Queue(); self.results=queue.Queue(); self.worker=None; self.closing=False
        root.title('Smart Rehabilitation | V46'); root.geometry(f'{min(1000,root.winfo_screenwidth()-40)}x{min(640,root.winfo_screenheight()-100)}'); root.minsize(650,480)
        root.configure(bg='#10243a')
        style=ttk.Style(); style.theme_use('clam')
        style.configure('.',font=('Segoe UI',10),background='#f1f5f9',foreground='#18334b')
        style.configure('TFrame',background='#f1f5f9')
        style.configure('TLabel',background='#f1f5f9')
        style.configure('TButton',padding=7,background='#dce7ef',foreground='#18334b')
        style.map('TButton',background=[('active','#c6d9e6')])
        style.configure('Primary.TButton',background='#087e83',foreground='white',font=('Segoe UI',10,'bold'))
        style.map('Primary.TButton',background=[('disabled','#b4c5cc'),('active','#09696e')],foreground=[('disabled','#526675')])
        style.configure('TNotebook',background='#10243a',borderwidth=0)
        style.configure('TNotebook.Tab',padding=(16,7),background='#dce7ef')
        style.map('TNotebook.Tab',background=[('selected','#f1f5f9')],foreground=[('selected','#087e83')])
        style.configure('Metric.TLabel',font=('Segoe UI',13,'bold'),foreground='#087e83')
        style.configure('Treeview',rowheight=28,background='white',fieldbackground='white',foreground='#18334b')
        style.configure('Treeview.Heading',background='#dce7ef',font=('Segoe UI',10,'bold'))
        style.map('Treeview',background=[('selected','#087e83')],foreground=[('selected','white')])
        header=tk.Frame(root,bg='#10243a'); header.pack(fill='x',padx=18,pady=(10,4))
        tk.Label(header,text='SMART REHABILITATION',font=('Segoe UI',19,'bold'),bg='#10243a',fg='white').pack(anchor='w')
        tk.Label(header,text='Exercise Analysis  /  V46  /  Experimental prototype',font=('Segoe UI',10),bg='#10243a',fg='#a9c9d9').pack(anchor='w')
        self.tabs=ttk.Notebook(root); self.tabs.pack(fill='both',expand=True,padx=12,pady=8)
        self.setup=ttk.Frame(self.tabs,padding=10); self.live=ttk.Frame(self.tabs,padding=12); self.history=ttk.Frame(self.tabs,padding=12)
        for page,name in [(self.setup,'Session setup'),(self.live,'Live exercise'),(self.history,'History & results')]: self.tabs.add(page,text=name)
        self.vars={}
        fields=[('Distance (cm)','200',None),('Height (cm)','50',None),('Leg / camera side','RIGHT',['RIGHT','LEFT']),('Lighting','GOOD',['GOOD','MODERATE','POOR']),('Clothing','SHORTS',None),('Measurement method','ESTIMATED',['ESTIMATED','MEASURED']),('Screenshots','Y',['Y','N']),('Video recording','RAW',['OFF','RAW','OVERLAY','BOTH'])]
        for i,(name,default,choices) in enumerate(fields):
            v=tk.StringVar(value=default); self.vars[name]=v; ttk.Label(self.setup,text=name).grid(row=i,column=0,sticky='w',pady=2,padx=8)
            w=ttk.Combobox(self.setup,textvariable=v,values=choices,state='readonly') if choices else ttk.Entry(self.setup,textvariable=v)
            w.grid(row=i,column=1,sticky='ew',pady=2)
        self.setup.columnconfigure(1,weight=1)
        ttk.Label(self.setup,text='Full model | 320 x 240 inference | 10 s warmup | 60 s measurement').grid(row=8,columnspan=2,pady=5)
        ttk.Label(self.setup,text='Sit sideways, keep hip, knee and ankle visible. Avoid backlighting.\nMove slowly, hold extension briefly, and never force your knee.\nExperimental prototype — not a clinical assessment.',wraplength=700).grid(row=9,columnspan=2,pady=4)
        self.start=ttk.Button(self.setup,text='Open camera',style='Primary.TButton',command=self.launch); self.start.grid(row=10,columnspan=2,pady=8)
        self.status=tk.StringVar(value='Ready'); ttk.Label(self.live,textvariable=self.status,style='Metric.TLabel').pack(pady=4)
        self.preview=ttk.Label(self.live,anchor='center')
        self.metrics=tk.StringVar(value='Reps: -- | Angle: -- | GES: -- | MQS: --'); ttk.Label(self.live,textvariable=self.metrics,style='Metric.TLabel').pack(pady=6)
        bar=ttk.Frame(self.live); bar.pack(pady=6); self.arm=ttk.Button(bar,text='Arm session  [S]',style='Primary.TButton',command=self.arm_session,state='disabled'); self.arm.pack(side='left',padx=5); self.stop=ttk.Button(bar,text='Stop & save  [Q]',command=self.stop_session,state='disabled'); self.stop.pack(side='left',padx=5)
        self.preview.pack(fill='both',expand=True)
        root.bind('<KeyPress-s>',self.arm_session); root.bind('<KeyPress-S>',self.arm_session)
        root.bind('<KeyPress-q>',self.stop_session); root.bind('<KeyPress-Q>',self.stop_session)
        ttk.Button(self.history,text='Refresh history',style='Primary.TButton',command=self.refresh).pack(side='top',anchor='w',pady=(0,8))
        table=ttk.Frame(self.history); table.pack(fill='both',expand=True)
        cols=('date','leg','reps','ges','mqs','tracking','end'); self.tree=ttk.Treeview(table,columns=cols,show='headings',height=15)
        for c in cols: self.tree.heading(c,text=c.upper()); self.tree.column(c,width=155 if c=='date' else 90,minwidth=55,anchor='center')
        scroll=ttk.Scrollbar(table,orient='vertical',command=self.tree.yview); self.tree.configure(yscrollcommand=scroll.set); scroll.pack(side='right',fill='y'); self.tree.pack(side='left',fill='both',expand=True)
        self.detail=tk.StringVar(); ttk.Label(self.history,textvariable=self.detail,wraplength=900).pack(pady=5)
        self.tree.bind('<<TreeviewSelect>>',self.details); self.rows={}; self.refresh(); root.protocol('WM_DELETE_WINDOW',self.close); root.after(40,self.poll)
    def refresh(self):
        self.tree.delete(*self.tree.get_children()); self.rows={}
        for p in sorted(ROOT.glob('knee_session_summary_profile_v45h_*.csv'),reverse=True):
            try:
                with p.open(newline='',encoding='utf-8') as f: r=next(csv.DictReader(f))
                stamp=p.stem[-15:]
                try: stamp=datetime.strptime(stamp,'%Y%m%d_%H%M%S').strftime('%d/%m/%Y %H:%M:%S')
                except ValueError: pass
                iid=self.tree.insert('', 'end',values=(stamp,r.get('final_leg'),r.get('final_counter'),r.get('average_quality_score'),r.get('average_mqs'),r.get('session_tracking_validity_percent'),r.get('termination_reason'))); self.rows[iid]=(p,r)
            except (OSError,StopIteration,csv.Error): continue
    def details(self,event=None):
        sel=self.tree.selection()
        if sel:
            p,r=self.rows[sel[0]]; self.detail.set(f'{p.name} | Attempts: {r.get("detected_attempts")} | CSV integrity: {r.get("csv_logging_ok")} | Video: {r.get("video_status")}')
    def launch(self):
        if self.worker and self.worker.is_alive(): return
        v={k:x.get().strip() for k,x in self.vars.items()}
        try:
            for k in ('Distance (cm)','Height (cm)'):
                n=float(v[k].replace(',','.')); assert math.isfinite(n) and n>0
            if not (ROOT/'pose_landmarker_full.task').is_file(): raise ValueError('Missing pose_landmarker_full.task')
        except (ValueError,AssertionError) as e: messagebox.showerror('Setup',str(e) or 'Enter positive distance and height'); return
        answers=iter([v['Distance (cm)'],v['Height (cm)'],v['Leg / camera side'],v['Lighting'],v['Clothing'] or 'UNSPECIFIED',v['Measurement method'],v['Leg / camera side'],v['Screenshots'],v['Video recording'],'2','3'])
        self.keys=queue.Queue(); self.frames=queue.Queue(1); self.status.set('Opening camera... Please wait'); self.metrics.set('Reps: -- | Angle: -- | GES: -- | MQS: --'); self.start.configure(state='disabled'); self.stop.configure(state='normal'); self.tabs.select(self.live)
        def display(frame, data):
            try: self.frames.get_nowait()
            except queue.Empty: pass
            self.frames.put_nowait((frame,data))
            try: return self.keys.get_nowait()
            except queue.Empty: return 255
        def run():
            try: engine.main(input_fn=lambda prompt:next(answers),display_fn=display, application_version="V46"); self.results.put(None)
            except BaseException: self.results.put(traceback.format_exc())
        self.worker=threading.Thread(target=run,daemon=False); self.worker.start()
    def arm_session(self,event=None):
        if self.worker and self.worker.is_alive() and str(self.arm['state'])!='disabled' and self.tabs.select()==str(self.live): self.keys.put(ord('s'))
    def stop_session(self,event=None):
        if event is not None and (self.tabs.select()!=str(self.live) or str(self.stop['state'])=='disabled'): return
        self.keys.put(ord('q')); self.stop.configure(state='disabled'); self.arm.configure(state='disabled'); self.status.set('Stopping and saving...')
    def poll(self):
        try:
            frame,d=self.frames.get_nowait(); h0,w0=frame.shape[:2]; scale=min(1,480/w0,360/h0,max(1,self.preview.winfo_width()-8)/w0,max(1,self.preview.winfo_height()-8)/h0) if self.preview.winfo_width()>20 and self.preview.winfo_height()>20 else min(1,480/w0,360/h0); frame=engine.cv2.resize(frame,(max(1,int(w0*scale)),max(1,int(h0*scale))),interpolation=engine.cv2.INTER_AREA) if scale<1 else frame; rgb=engine.cv2.cvtColor(frame,engine.cv2.COLOR_BGR2RGB); h,w=rgb.shape[:2]; self.photo=tk.PhotoImage(data=f'P6\n{w} {h}\n255\n'.encode()+rgb.tobytes(),format='PPM'); self.preview.configure(image=self.photo)
            self.status.set(d['phase']+' | '+d['status']); self.metrics.set(f"Reps: {d['reps']} | Angle: {d['angle']} | GES: {d['ges']} | MQS: {d['mqs']}")
            if not self.closing and str(self.stop['state'])!='disabled': self.arm.configure(state='normal' if d['phase']=='SETUP' else 'disabled')
        except queue.Empty: pass
        try:
            err=self.results.get_nowait(); self.start.configure(state='normal'); self.stop.configure(state='disabled'); self.arm.configure(state='disabled'); self.refresh(); self.status.set('Session ended'); self.tabs.select(self.history)
            if err and not self.closing: messagebox.showerror('Session error',err)
        except queue.Empty: pass
        if self.closing and (not self.worker or not self.worker.is_alive()): self.root.destroy(); return
        self.root.after(40,self.poll)
    def close(self):
        if self.worker and self.worker.is_alive(): self.closing=True; self.stop_session()
        else: self.root.destroy()

if __name__=='__main__':
    root=tk.Tk(); App(root); root.mainloop()
