from pathlib import Path
import os,csv
def summarize():
    fields={'time_ms':'gpu__time_duration.sum','regs':'launch__registers_per_thread','sm_pct':'sm__throughput.avg.pct_of_peak_sustained_elapsed','occ_pct':'sm__warps_active.avg.pct_of_peak_sustained_active','tensor_pct':'sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active','issue_pct':'smsp__issue_active.avg.pct_of_peak_sustained_active','long_score_pct':'smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct','dram_GB':'dram__bytes_read.sum','L2_pct':'lts__t_sector_hit_rate.pct','TEX_Msectors':'lts__t_sectors_srcunit_tex_op_read.sum','st_conflicts':'l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum','ld_conflicts':'l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum','dram_write':'dram__bytes_write.sum'}
    with open('data/ncu.csv','w') as f:
        out=csv.writer(f,lineterminator='\n');out.writerow(['method','colorful',*fields]);print(*fields)
        for p in sorted(Path(os.environ['Y']).glob('profile-*.csv')):
            a=list(csv.reader(p.open()))
            if len(a)<3:continue
            rec=dict(zip(a[0],a[-1]))
            row=[*p.stem.split('-')[1:],*[round(float(rec[v])/({'time_ms':1e6,'dram_GB':1e9,'TEX_Msectors':1e6}.get(k,1)),4) for k,v in fields.items()]]
            out.writerow(row);print(*row)
if __name__=='__main__':summarize()
