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
        ttk.Button(self.history,text='Open session report',style='Primary.TButton',command=self.report).pack(pady=4)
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
    def report(self):
        sel=self.tree.selection()
        if not sel:
            messagebox.showinfo('Session report','Select a session first.'); return
        p,r=self.rows[sel[0]]
        stamp=p.stem[-15:]
        def read_rows(prefix):
            try:
                with (ROOT / (prefix+stamp+'.csv')).open(newline='',encoding='utf-8-sig') as f:
                    return list(csv.DictReader(f)), ''
            except (OSError,csv.Error,UnicodeError) as e:
                return [], str(e)
        angles,ae=read_rows('knee_diagnostic_profile_v45h_')
        reps,re=read_rows('knee_quality_scores_profile_v45h_')
        win=tk.Toplevel(self.root); win.title('Session report | '+stamp)
        win.geometry(f'{min(940,win.winfo_screenwidth()-40)}x{min(680,win.winfo_screenheight()-100)}')
        outer=ttk.Frame(win,padding=10); outer.pack(fill='both',expand=True)
        ttk.Label(outer,text='KNEE EXTENSION | '+stamp,style='Metric.TLabel').pack(anchor='w')
        def val(k): return r.get(k) or 'N/A'
        stats=[('Attempts','detected_attempts'),('Completed','completed_repetitions_all_resets'),('Incomplete','incomplete_attempts'),('Aborted','aborted_attempts'),('Unfinished','unfinished_attempts'),('Completion (%)','session_completion_rate_percent'),('Average GES','average_quality_score'),('Average MQS','average_mqs'),('Tracking (%)','session_tracking_validity_percent'),('Scored','scored_repetitions'),('Unscored','completed_unscored'),('FPS','processing_fps')]
        metrics=ttk.Frame(outer); metrics.pack(fill='x',pady=5)
        for i,(label,key) in enumerate(stats):
            ttk.Label(metrics,text=label+': '+val(key)).grid(row=i//3,column=i%3,sticky='w',padx=5,pady=2)
            metrics.columnconfigure(i%3,weight=1)
        tabs=ttk.Notebook(outer); tabs.pack(fill='both',expand=True)
        graph=ttk.Frame(tabs,padding=6); detail=ttk.Frame(tabs,padding=6)
        tabs.add(graph,text='Angle over time'); tabs.add(detail,text='Scored repetitions')
        ttk.Label(graph,text='Measured angle (degrees) | dashed: extension threshold 165 degrees').pack(anchor='w')
        canvas=tk.Canvas(graph,bg='white',highlightthickness=0); canvas.pack(fill='both',expand=True)
        def number(v):
            try:
                n=float(v); return n if math.isfinite(n) else None
            except (TypeError,ValueError): return None
        points=[]
        for row in angles:
            t=number(row.get('time_seconds')); a=number(row.get('smoothed_angle'))
            if t is None or t<0: continue
            if row.get('landmarks_visible','').lower() not in ('true','1') or a is None or not 0<=a<=180: a=None
            points.append((t,a))
        points.sort(key=lambda x:x[0])
        def draw(event=None):
            canvas.delete('all'); w=canvas.winfo_width(); h=canvas.winfo_height()
            if w<100 or h<100: return
            if not any(a is not None for t,a in points):
                canvas.create_text(w/2,h/2,text='No valid angle data available',fill='#18334b'); return
            left,right,top,bottom=48,w-18,18,h-35
            end=max(1,max(t for t,a in points),number(r.get('measurement_duration_seconds')) or 0)
            x=lambda t:left+t/end*(right-left)
            y=lambda a:bottom-a/180*(bottom-top)
            for a in (0,45,90,135,165,180):
                canvas.create_line(left,y(a),right,y(a),fill='#d97706' if a==165 else '#dce7ef',dash=(4,3) if a==165 else ())
                canvas.create_text(left-6,y(a),text=str(a),anchor='e',fill='#18334b')
            for i in range(7):
                t=end*i/6; canvas.create_text(x(t),bottom+15,text=f'{t:.1f}',fill='#18334b')
            canvas.create_text((left+right)/2,h-6,text='Measurement time (s)',fill='#18334b')
            prev=None
            for t,a in points:
                if a is None: prev=None; continue
                if prev is not None and t-prev[0]<=1.5: canvas.create_line(x(prev[0]),y(prev[1]),x(t),y(a),fill='#087e83',width=2)
                canvas.create_oval(x(t)-1,y(a)-1,x(t)+1,y(a)+1,fill='#087e83',outline='')
                prev=(t,a)
        canvas.bind('<Configure>',draw)
        ttk.Label(graph,text='Missing/invalid observations are not interpolated. '+('CSV unavailable: '+ae if ae else ''),wraplength=750).pack(anchor='w')
        cols=('Rep','End (s)','Peak (deg)','Duration (s)','GES','MQS','Tracking (%)')
        keys=('repetition','time_seconds','max_angle','duration_seconds','total_score','movement_quality_score','tracking_validity_percent')
        table=ttk.Frame(detail); table.pack(fill='both',expand=True)
        tree=ttk.Treeview(table,columns=cols,show='headings')
        for c in cols: tree.heading(c,text=c); tree.column(c,width=90,minwidth=55,anchor='center')
        scroll=ttk.Scrollbar(table,orient='vertical',command=tree.yview); tree.configure(yscrollcommand=scroll.set); scroll.pack(side='right',fill='y'); tree.pack(fill='both',expand=True)
        for row in reps: tree.insert('','end',values=[row.get(k) or 'N/A' for k in keys])
        ttk.Label(detail,text=f'{len(reps)} scored rows. Incomplete and aborted attempts are reported in the session totals. '+('CSV unavailable: '+re if re else ''),wraplength=750).pack(anchor='w')
        ttk.Label(outer,text='Experimental heuristic, not a clinical assessment. Tracking validity is not angle accuracy.',wraplength=750).pack(anchor='w',pady=4)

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
