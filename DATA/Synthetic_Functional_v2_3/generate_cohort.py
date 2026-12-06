"""Generate/validate all 30 batches; safe resume requires valid existing manifests."""
from generate_v2 import ROOT,read,generate
from validate_v2 import validate
from assemble_v2 import main as assemble

if __name__=='__main__':
    c=read(ROOT/'config.json')
    for category,count in c['counts'].items():
        if count%10:raise ValueError('Cohort counts must be multiples of ten')
        for start in range(1,count+1,10):
            out=ROOT/f'{category}_batch_{(start-1)//10+1:03d}'
            if not out.exists():generate(category,start,10,out)
            else:
                m=read(out/'manifest.json')
                if (m['category'],m['start'],m['count'])!=(category,start,10):raise ValueError('Existing batch is not expected batch')
            validate(out)
    assemble()
