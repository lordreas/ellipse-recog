"""Remove ROS configuration/visualization glue; retain published matcher code."""
from pathlib import Path
import hashlib,json,re,subprocess


def remove_functions(text,names,declarations=False):
    for name in names:
        pattern=re.compile(r'\bvoid\s+'+name+r'\s*\(')
        match=pattern.search(text)
        if match is None: continue
        if declarations:
            end=text.index(';',match.start())+1
        else:
            start=text.index('{',match.end()); level=1; end=start+1
            while level:
                if text[end]=='{':level+=1
                if text[end]=='}':level-=1
                end+=1
        text=text[:match.start()]+text[end:]
    return text


root=Path('external/standalone');root.mkdir(exist_ok=True)
manifest={}
for kind,header,source,names in [
 ('btc','btc.h','btc.cpp',['publish_std','publish_std_list','publish_binary','CalcQuation','pubPlane']),
 ('std','STDesc.h','STDesc.cpp',['read_parameters','publish_std_pairs'])]:
    target=root/kind;(target/'include').mkdir(parents=True,exist_ok=True)
    src=Path('external')/kind
    for rel,is_header in [(Path('include')/header,True),(Path('src')/source,False)]:
        text=(src/rel).read_text()
        text=remove_functions(text,names,is_header)
        text=re.sub(r'^#include [<"](?:ros/|cv_bridge/|visualization_msgs/).*\n','',text,flags=re.M)
        if kind=='btc' and not is_header:
            text=text.replace('for (auto iter = origin_list.end() - 1;',
                              'if (origin_list.empty()) return;\n  for (auto iter = origin_list.end() - 1;')
            text=text.replace('int K = config_setting_.descriptor_near_num_;',
                              'int K = std::min<int>(config_setting_.descriptor_near_num_, key_cloud.size());')
        if kind=='std' and not is_header:
            text=text.replace('int near_num = config_setting_.descriptor_near_num_;',
                              'int near_num = std::min<int>(config_setting_.descriptor_near_num_, corner_points->size());')
            text=text.replace('int K = 3;', 'int K = std::min<int>(3, target_cloud->size());')
        if is_header:
            text='#include <chrono>\n#include <iostream>\n#include <pcl/common/transforms.h>\n#define ROS_ERROR_STREAM(x) (std::cerr << x << std::endl)\n'+text
        # Ceres 2.2 replaces the removed LocalParameterization API with manifolds.
        text=text.replace('ceres::LocalParameterization *q_parameterization =\n      new ceres::EigenQuaternionParameterization();',
                          'ceres::Manifold *q_parameterization = new ceres::EigenQuaternionManifold();')
        out=target/('include/'+header if is_header else source);out.write_text(text)
    manifest[kind]={'commit':subprocess.check_output(['git','-C',str(src),'rev-parse','HEAD'],text=True).strip(),
                    'removed_glue':names,
                    'safety_fixes': ['Guard empty plane lists before end()-1', 'Clamp triangle neighbor count to available vertices'] if kind=='btc' else ['Clamp triangle and verification neighbor counts to available points'],
                    'source_sha256':hashlib.sha256((src/'src'/source).read_bytes()).hexdigest()}
(root/'provenance.json').write_text(json.dumps(manifest,indent=2)+'\n')
