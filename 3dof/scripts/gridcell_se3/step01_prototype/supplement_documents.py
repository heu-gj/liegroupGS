from common import *
def main():
    d=read(OUT/'independent_interface_audit.json');assert d['passed']
    p=OUT/'step01_report.md';s=p.read_text();heading='## 独立接口补充复核';assert heading not in s
    table='|补充检查|最大绝对误差|\n|---|---:|\n'+''.join(f'|{k}|{v:.12g}|\n' for k,v in d['errors'].items())
    s+='\n'+heading+'\n\n为避免只测试与pose自身交换的增量，另外用128个独立随机eta核对Ad共轭、hat共轭、Ad逆、Lie bracket不变性、左右转换和有限平移耦合。同时穷举24个proper cubic rotations及576对组合。9项补充检查全部通过：\n\n'+table+'\n这是32项核心实现测试之外的独立复核，完整数据在independent_interface_audit.json。\n\n位置与旋转单分支的6列Jacobian各有3个零奇异值，完整列condition为无穷；JSON以null保存该值，condition_number_nonzero=1只描述非零子空间。联合分支完整condition有限，前文已列。\n'
    p.write_text(s)
    print('SUPPLEMENTAL CHECKS DOCUMENTED',flush=True)
if __name__=='__main__':main()
