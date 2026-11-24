"""CPU checks for independent score reconstruction, including negative controls."""
from pathlib import Path
import tempfile
import unittest
import numpy as np
from .audit import audit


class AuditTest(unittest.TestCase):
    def test_reconstruction_and_bad_factor_rejection(self):
        with tempfile.TemporaryDirectory() as folder:
            f=Path(folder); rng=np.random.default_rng(5); n,d=7,64
            x=rng.normal(size=(n,d)).astype('f4');x/=np.linalg.norm(x,axis=1)[:,None]
            c=rng.normal(size=(1,d)).astype('f4')*.01
            q=rng.normal(size=(n,d)).astype('f4');q/=np.linalg.norm(q,axis=1)[:,None]
            P=np.linalg.qr(rng.normal(size=(d,d)))[0].astype('f4')
            r=(x.astype('f8')-c)@P; L=np.linalg.norm(r,axis=1);o=r/L[:,None]
            codes=np.clip(np.rint(o*160+127.5),0,255).astype('u1'); y=codes.astype('f8')-127.5
            g=np.sum(y*o,axis=1)
            with (f/'base').open('wb') as stream:
                np.array([n,d],'<i4').tofile(stream);x.tofile(stream)
            c.tofile(f/'centers');np.zeros(n,'<u4').tofile(f/'labels');np.arange(n,dtype='<u4').tofile(f/'samples')
            np.save(f/'queries.npy',q); prefix=f/'out'
            codes.tofile(str(prefix)+'.codes.u8');P.tofile(str(prefix)+'.rotation.f32')
            (x@P).tofile(str(prefix)+'.rotated.f32')
            args=dict(prefix=prefix,base=f/'base',centers=f/'centers',labels=f/'labels',samples=f/'samples',queries=f/'queries.npy')
            for method in ('torch','cuvs_slow'):
                factors=np.stack([1/g,L],1) if method=='torch' else np.stack([L*L+2*L*np.sum((c@P)*y,axis=1)/g,-2*L/g],1)
                factors.astype('f4').tofile(str(prefix)+'.factors.f32')
                result=audit(**args,method=method)
                self.assertLess(result['ip_rmse'],.01)
                factors*=2;factors.astype('f4').tofile(str(prefix)+'.factors.f32')
                with self.assertRaises(AssertionError): audit(**args,method=method)


if __name__=='__main__': unittest.main()
