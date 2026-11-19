import zlib,struct,sys
WANT=0x20caacf5
def find(z):
    i=0
    while True:
        i=z.find(b'PK\x03\x04',i)
        if i<0: return None
        meth,=struct.unpack('<H',z[i+8:i+10])
        cs,=struct.unpack('<I',z[i+18:i+22])
        nl,el=struct.unpack('<HH',z[i+26:i+30])
        if z[i+30:i+30+nl].endswith(b'engine/src/symbolic.rs'):
            return i+30+nl+el,meth,cs
        i+=4
def inf(b):
    try: return zlib.decompressobj(-15).decompress(b)
    except Exception: return None
for p in sys.argv[1:]:
    z=open(p,'rb').read(); r=find(z)
    if not r: print(p,'no header'); continue
    s,meth,cs=r; n=cs or 20000
    print(p,'data@',s,'method',meth,'csize',cs,flush=True)
    buf=bytearray(z[s:s+n+64])
    d=inf(bytes(buf))
    if d and zlib.crc32(d)==WANT: open('symbolic.fixed.rs','wb').write(d); print('CLEAN, no flip needed'); sys.exit()
    for i in range(n):
        for b in range(8):
            buf[i]^=1<<b
            d=inf(bytes(buf))
            if d and zlib.crc32(d)==WANT:
                open('symbolic.fixed.rs','wb').write(d)
                print('FIXED byte',i,'bit',b,len(d)); sys.exit()
            buf[i]^=1<<b
    print('no single-bit fix in',p)
