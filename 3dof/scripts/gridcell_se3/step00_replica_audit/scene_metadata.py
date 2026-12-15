"""Inspect source metadata and mesh vertices without loading a simulator."""
from common import *

def main():
    setup();scene=EXTERNAL/'office_0';config=read(EXTERNAL/'replica.scene_dataset_config.json');stage=read(scene/'habitat/replica_stage.stage_config.json');sem=read(scene/'semantic.json');info=read(scene/'habitat/info_semantic.json')
    refs={}
    for key in ('render_asset','semantic_descriptor_filename','semantic_asset','nav_asset'):
        p=(scene/'habitat'/stage[key]).resolve();refs[key]=dict(value=stage[key],resolved_path=str(p),exists=p.exists())
    mesh=scene/'mesh.ply'
    with mesh.open('rb') as f:
        lines=[]
        while True:
            line=f.readline().decode('ascii').strip();lines.append(line)
            if line=='end_header':break
        n=int(next(x for x in lines if x.startswith('element vertex ')).split()[-1]);offset=f.tell()
        props=lines[lines.index('element vertex '+str(n))+1:next(i for i,x in enumerate(lines) if x.startswith('element face '))]
        assert props==['property float x','property float y','property float z','property float nx','property float ny','property float nz','property uchar red','property uchar green','property uchar blue'],props
        dt=np.dtype([(k,'<f4') for k in ('x','y','z','nx','ny','nz')]+[(k,'u1') for k in ('red','green','blue')]);vertices=np.fromfile(f,dtype=dt,count=n);assert len(vertices)==n
        xyz=np.column_stack([vertices[k] for k in 'xyz']);assert np.isfinite(xyz).all()
    paths=[EXTERNAL/'replica.scene_dataset_config.json',scene/'habitat/replica_stage.stage_config.json',scene/'semantic.json',scene/'habitat/info_semantic.json',mesh]
    write('scene_metadata_audit.json',dict(source_files=[dict(path=str(p),size=p.stat().st_size,sha256=sha(p)) for p in paths],dataset_stage_defaults=config['stages'].get('default_attributes'),stage_metadata=stage,stage_reference_checks=refs,semantic_gravityDirection=sem.get('gravityDirection'),semantic_gravityCenter=sem.get('gravityCenter'),semantic_meta=sem.get('meta'),habitat_gravity_dir=info.get('gravity_dir'),semantic_classes_count=len(info.get('classes',[])),semantic_object_count=len(info.get('objects',[])),raw_mesh=dict(vertex_count=n,header=lines,vertex_data_offset=offset,XYZ_bounds={k:dict(min=float(xyz[:,i].min()),max=float(xyz[:,i].max())) for i,k in enumerate('XYZ')}),interpretation=['Raw asset config up=[0,0,1] and semantic gravity near -Z do not override canonical saved camera world +Y-up.','Capture conversion must be read from generator; do not apply source stage defaults directly to saved poses.','semantic meta timeUnit is segmentation processing metadata, not a camera timestamp.','Missing semantic descriptor reference is a metadata defect; RGB-D capture alignment was independently tested, not a new semantic-renderer execution.']))
    print('SCENE METADATA READ-ONLY AUDIT PASS',refs,flush=True)
if __name__=='__main__':main()
