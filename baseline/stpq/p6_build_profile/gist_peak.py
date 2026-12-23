"""Independent memory diagnostic. The first GIST profile retained the recovery inputs."""
from . import worker
from .common import *
assert exclusive()==read(OUT/'GIST/ENVIRONMENT_formal.json')['gpu_uuid']
worker.OUT=OUT/'GIST'/'isolated'
worker.OUT.mkdir(exist_ok=True)
dump(worker.OUT/'APPROVAL.json',read(OUT/'APPROVAL.json'))
worker.run('GIST','profile')
