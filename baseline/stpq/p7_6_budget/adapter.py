"""Opt-in builder over the validated P7 Context. Does not register a production default."""
from .selector import select,prior,encode

def candidate(context,hardware,parameters,b0,bmax,*,version='V2'):
    """Supply a fresh base-only P7 context and externally fixed fold/deployment parameters.

    Return (query-ready index or None, decision log). Query entry and arguments stay unchanged.
    Set version='V0' for the previous B path at the experimental 120% cap.
    """
    if version=='V2':
        log=select(context,hardware,parameters,b0,bmax,stage=2)
    elif version=='V0':
        if bmax!=context.meta['cap_bytes']*6//5:
            raise ValueError('P7.5 rollback expects the archived upper cap')
        log=prior.run(context,120,hardware,parameters,'B')
    else:
        raise ValueError(version)
    shape=log['decision']['s']
    return (encode(context,shape) if shape else None),log
