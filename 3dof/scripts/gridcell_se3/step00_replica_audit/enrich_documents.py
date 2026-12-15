"""Add independently inspected source metadata to the new audit documents only."""
from common import *

def main():
    meta=read(OUT/'scene_metadata_audit.json')
    assert meta['dataset_stage_defaults']['up']==[0,0,1]
    assert not meta['stage_reference_checks']['semantic_descriptor_filename']['exists']
    coord='''\n## 原始资产metadata的独立实读\n\n源replica.scene_dataset_config.json的stage defaults明确up=[0,0,1]、front=[0,1,0]；office_0/semantic.json的gravityDirection近似[.003593,-.000110,-.999994]，属于原始资产Z-up。它不覆盖已保存相机的canonical Y-up。mesh.ply实际读取589,517个vertex XYZ，header与坐标bounds见scene_metadata_audit.json；原始mesh坐标bounds不能直接与canonical相机bounds混用。\n\nstage_config的semantic_descriptor_filename指向info_semantic.txt，但文件不存在；实际有info_semantic.json。render_asset、semantic_asset、nav_asset引用均存在。该语义metadata问题不推翻已重投影验证的RGB-D数据，也不代表本轮执行过语义renderer。semantic.json/meta/timeUnit=second是分割处理元数据，不是相机采集timestamp。旧文件保持原样。\n'''
    risk='''\n原始metadata补充风险：源stage config Z-up与已保存相机Y-up不能混用；语义descriptor引用info_semantic.txt缺失（实际为JSON），未来若使用semantic loading必须单独核实。当前RGB-D任务不依赖语义标签；本轮只记录，不修复源资产。源semantic meta的timeUnit不能补造图像时间戳。详情见scene_metadata_audit.json。\n'''
    report='''\n## 原始场景metadata补充\n\n已实际读取源dataset/stage/semantic JSON和mesh vertex数据。源stage默认Z-up、semantic重力近-Z；保存v2相机已转换为canonical Y-up，不能重复转换。stage的info_semantic.txt引用缺失而info_semantic.json存在；这是后续语义加载需核查的问题，当前RGB-D对齐已独立验证。分割处理metadata中的second不是图像时间戳。原始文件没有修复。具体路径、SHA、mesh header/bounds及引用存在性见scene_metadata_audit.json。\n'''
    for name,addition in [('coordinate_convention.md',coord),('risk_register.md',risk),('step00_report.md',report)]:
        p=OUT/name;s=p.read_text();assert '原始metadata补充风险' not in s and '原始场景metadata补充' not in s and '原始资产metadata的独立实读' not in s;p.write_text(s+addition)
    p=OUT/'artifact_inventory.json';inventory=read(p);inventory['additional_source_metadata_audit']='scene_metadata_audit.json';inventory['additional_actual_source_files']=meta['source_files'];p.write_text(json.dumps(inventory,ensure_ascii=False,indent=2)+'\n')
    print('NEW AUDIT DOCUMENTS ENRICHED ONLY',flush=True)
if __name__=='__main__':main()
