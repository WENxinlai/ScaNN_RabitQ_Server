from .bench import *
def main(ds):
    good=passed()
    assert good
    bench(inputs(ds),'SELECTION',{'B':['V0']+good})
if __name__=='__main__':execute('selection',main)
