// src/symbolic.rs — Inter-block Symbolic Execution Engine
//
// Executes the CFG across block boundaries, propagating symbolic state.
// Performs:
//   - Constant folding (ADD/SUB/AND/SHR of known constants evaluated)
//   - Type inference from usage patterns
//   - Calldata parameter recovery (CALLDATALOAD offset -> param index)
//   - Require/revert pattern matching
//   - Access control pattern detection
//   - Return value tracking

use crate::cfg::CFG;
use crate::disasm::Disassembly;
use crate::types::{CalldataParam, EvmType, TypeCtx};
use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};

// ── Symbolic Value (richer than decompiler.rs Sym) ────────────────────────

#[derive(Clone, Debug, PartialEq)]
pub enum Val {
    // Constants
    Const(u64),
    Const256(Vec<u8>), // full 32-byte constant

    // EVM context
    MsgSender,
    MsgValue,
    MsgData,
    TxOrigin,
    BlockTimestamp,
    BlockNumber,
    BlockCoinbase,
    ChainId,
    SelfBalance,
    Gasleft,
    AddrThis,

    // Calldata
    CalldataLoad {
        offset: Box<Val>,
    },
    CalldataSize,

    // Storage
    SLoad {
        slot: Box<Val>,
    },

    // Memory
    MLoad {
        offset: Box<Val>,
    },
    ReturnData {
        offset: Box<Val>,
    },

    // Arithmetic — with constant folding
    Add(Box<Val>, Box<Val>),
    Sub(Box<Val>, Box<Val>),
    Mul(Box<Val>, Box<Val>),
    Div(Box<Val>, Box<Val>),
    Mod(Box<Val>, Box<Val>),
    Exp(Box<Val>, Box<Val>),
    AddMod(Box<Val>, Box<Val>, Box<Val>),

    // Bitwise
    And(Box<Val>, Box<Val>),
    Or(Box<Val>, Box<Val>),
    Xor(Box<Val>, Box<Val>),
    Not(Box<Val>),
    Shl {
        shift: Box<Val>,
        value: Box<Val>,
    },
    Shr {
        shift: Box<Val>,
        value: Box<Val>,
    },
    Sar {
        shift: Box<Val>,
        value: Box<Val>,
    },
    Byte {
        index: Box<Val>,
        value: Box<Val>,
    },

    // Comparison
    Lt(Box<Val>, Box<Val>),
    Gt(Box<Val>, Box<Val>),
    Slt(Box<Val>, Box<Val>),
    Sgt(Box<Val>, Box<Val>),
    Eq(Box<Val>, Box<Val>),
    IsZero(Box<Val>),

    // Hash
    Keccak256 {
        offset: Box<Val>,
        length: Box<Val>,
    },

    // Call results
    CallSuccess {
        gas: Box<Val>,
        to: Box<Val>,
        value: Box<Val>,
    },
    StaticCallSuccess {
        gas: Box<Val>,
        to: Box<Val>,
    },
    CreateAddr,
    Create2Addr {
        salt: Box<Val>,
    },

    // Typed param (recovered from ABI decode pattern)
    Param {
        index: usize,
        ty: EvmType,
    },

    // Local variable (SSA-like name after assignment)
    Local(String),

    // Phi node for block-merge points
    Phi(Vec<Val>),

    Unknown(String),
}

impl Val {
    /// Constant folding — evaluate if all operands are known constants
    pub fn fold(&self) -> Val {
        match self {
            Val::Add(a, b) => match (a.fold(), b.fold()) {
                (Val::Const(x), Val::Const(y)) => Val::Const(x.wrapping_add(y)),
                (fa, fb) => Val::Add(Box::new(fa), Box::new(fb)),
            },
            Val::Sub(a, b) => match (a.fold(), b.fold()) {
                (Val::Const(x), Val::Const(y)) => Val::Const(x.wrapping_sub(y)),
                (fa, fb) => Val::Sub(Box::new(fa), Box::new(fb)),
            },
            Val::Mul(a, b) => match (a.fold(), b.fold()) {
                (Val::Const(x), Val::Const(y)) => Val::Const(x.wrapping_mul(y)),
                (fa, fb) => Val::Mul(Box::new(fa), Box::new(fb)),
            },
            Val::Div(a, b) => match (a.fold(), b.fold()) {
                (Val::Const(x), Val::Const(y)) if y != 0 => Val::Const(x / y),
                (fa, fb) => Val::Div(Box::new(fa), Box::new(fb)),
            },
            Val::And(a, b) => match (a.fold(), b.fold()) {
                (Val::Const(x), Val::Const(y)) => Val::Const(x & y),
                // AND with address mask (20 bytes = 0xffffffffffffffffffffffffffffffffffffffff)
                (Val::Const(x), fb) if x == 0xffffffffffffffff => {
                    Val::And(Box::new(Val::Const(x)), Box::new(fb))
                }
                (_, Val::Const(0)) => Val::Const(0),
                (fa, fb) => Val::And(Box::new(fa), Box::new(fb)),
            },
            Val::Or(a, b) => match (a.fold(), b.fold()) {
                (Val::Const(x), Val::Const(y)) => Val::Const(x | y),
                (Val::Const(0), fb) => fb,
                (fa, Val::Const(0)) => fa,
                (fa, fb) => Val::Or(Box::new(fa), Box::new(fb)),
            },
            Val::Shr { shift, value } => match (shift.fold(), value.fold()) {
                (Val::Const(s), Val::Const(v)) => Val::Const(v >> s.min(63)),
                (Val::Const(96), fv) => {
                    Val::And(Box::new(fv), Box::new(Val::Unknown("address_mask".into())))
                } // >> 96 = extract address
                (fs, fv) => Val::Shr {
                    shift: Box::new(fs),
                    value: Box::new(fv),
                },
            },
            Val::Shl { shift, value } => match (shift.fold(), value.fold()) {
                (Val::Const(s), Val::Const(v)) => Val::Const(v.wrapping_shl(s.min(63) as u32)),
                (fs, fv) => Val::Shl {
                    shift: Box::new(fs),
                    value: Box::new(fv),
                },
            },
            Val::IsZero(v) => match v.fold() {
                Val::Const(0) => Val::Const(1),
                Val::Const(_) => Val::Const(0),
                fv => Val::IsZero(Box::new(fv)),
            },
            Val::Eq(a, b) => match (a.fold(), b.fold()) {
                (Val::Const(x), Val::Const(y)) => Val::Const(if x == y { 1 } else { 0 }),
                (fa, fb) => Val::Eq(Box::new(fa), Box::new(fb)),
            },
            Val::Lt(a, b) => match (a.fold(), b.fold()) {
                (Val::Const(x), Val::Const(y)) => Val::Const(if x < y { 1 } else { 0 }),
                (fa, fb) => Val::Lt(Box::new(fa), Box::new(fb)),
            },
            Val::Gt(a, b) => match (a.fold(), b.fold()) {
                (Val::Const(x), Val::Const(y)) => Val::Const(if x > y { 1 } else { 0 }),
                (fa, fb) => Val::Gt(Box::new(fa), Box::new(fb)),
            },
            Val::Not(v) => match v.fold() {
                Val::Const(x) => Val::Const(!x),
                fv => Val::Not(Box::new(fv)),
            },
            other => other.clone(),
        }
    }

    /// Render as readable Solidity expression
    pub fn render(&self) -> String {
        match self {
            Val::Const(0) => "0".into(),
            Val::Const(v) => {
                // Try to detect common constants
                match v {
                    1 => "1".into(),
                    0xffffffff => "type(uint32).max".into(),
                    0xffffffffffffffff => "type(uint64).max".into(),
                    _ if *v < 10000 => format!("{v}"),
                    _ => format!("0x{v:x}"),
                }
            }
            Val::Const256(b) => format!("0x{}", hex::encode(b)),
            Val::MsgSender => "msg.sender".into(),
            Val::MsgValue => "msg.value".into(),
            Val::MsgData => "msg.data".into(),
            Val::TxOrigin => "tx.origin".into(),
            Val::BlockTimestamp => "block.timestamp".into(),
            Val::BlockNumber => "block.number".into(),
            Val::BlockCoinbase => "block.coinbase".into(),
            Val::ChainId => "block.chainid".into(),
            Val::SelfBalance => "address(this).balance".into(),
            Val::Gasleft => "gasleft()".into(),
            Val::AddrThis => "address(this)".into(),

            Val::CalldataLoad { offset } => match offset.as_ref() {
                Val::Const(0) => "msg.data[0:32]".into(),
                Val::Const(4) => "_param0".into(),
                Val::Const(36) => "_param1".into(),
                Val::Const(68) => "_param2".into(),
                Val::Const(100) => "_param3".into(),
                Val::Const(n) => {
                    let idx = (n.saturating_sub(4)) / 32;
                    format!("_param{idx}")
                }
                o => format!("calldataload({})", o.render()),
            },
            Val::CalldataSize => "msg.data.length".into(),

            Val::SLoad { slot } => match slot.as_ref() {
                Val::Const(0) => "owner".into(),
                Val::Const(1) => "profitWallet".into(),
                Val::Const(2) => "totalSupply".into(),
                Val::Const(5) => "paused".into(),
                Val::Const(n) => format!("_slot{n}"),
                s => format!("sload({})", s.render()),
            },

            Val::MLoad { offset } => match offset.as_ref() {
                Val::Const(0x40) => "mload(0x40)".into(), // free memory pointer
                o => format!("mload({})", o.render()),
            },

            Val::ReturnData { offset } => format!("returndata[{}]", offset.render()),

            Val::Add(a, b) => {
                // Detect mload(0x40) + n = memory allocation
                if let Val::MLoad { offset } = a.as_ref() {
                    if let Val::Const(0x40) = offset.as_ref() {
                        return format!("(freePtr + {})", b.render());
                    }
                }
                format!("({} + {})", a.render(), b.render())
            }
            Val::Sub(a, b) => format!("({} - {})", a.render(), b.render()),
            Val::Mul(a, b) => format!("({} * {})", a.render(), b.render()),
            Val::Div(a, b) => format!("({} / {})", a.render(), b.render()),
            Val::Mod(a, b) => format!("({} % {})", a.render(), b.render()),
            Val::Exp(a, b) => format!("({} ** {})", a.render(), b.render()),
            Val::AddMod(a, b, n) => format!("addmod({},{},{})", a.render(), b.render(), n.render()),

            Val::And(a, b) => {
                // Detect address masking: AND with 0x...ffffffffffffffffffffffffffffffffffffffff
                match (a.as_ref(), b.as_ref()) {
                    (Val::Unknown(s), inner) | (inner, Val::Unknown(s)) if s == "address_mask" => {
                        format!("address({})", inner.render())
                    }
                    _ => format!("({} & {})", a.render(), b.render()),
                }
            }
            Val::Or(a, b) => format!("({} | {})", a.render(), b.render()),
            Val::Xor(a, b) => format!("({} ^ {})", a.render(), b.render()),
            Val::Not(v) => format!("~{}", v.render()),

            Val::Shr { shift, value } => {
                // >> 224 on first calldata word = selector extraction
                if let Val::Const(224) = shift.as_ref() {
                    return "msg.sig".into();
                }
                // >> 96 = address extraction from packed slot
                if let Val::Const(96) = shift.as_ref() {
                    return format!("address({})", value.render());
                }
                format!("({} >> {})", value.render(), shift.render())
            }
            Val::Shl { shift, value } => format!("({} << {})", value.render(), shift.render()),
            Val::Sar { shift, value } => {
                format!("(int256({}) >> {})", value.render(), shift.render())
            }
            Val::Byte { index, value } => format!("byte({}, {})", index.render(), value.render()),

            Val::Lt(a, b) => format!("({} < {})", a.render(), b.render()),
            Val::Gt(a, b) => format!("({} >}������L��a!, b.render()),
    e } => {
  < e } => {
  Val::Gt(a, b) => format!("({} >}������L�ga!, b.render()),
    e } => {
  > e } => {
  Val::Gt(a, b) => format!("({} >}������L),
         r()),
       r)    Val::Gt(a, b) => format!("({} >}������L},
                Val::Shr { shifisz    isz    x     bool x address extraction from packe},
           =        if let Val::Const(96) = shift.as_ref() {
 bool                   format!("address({})", value.render());
                )        Val::N)", value.rende{} >}������LIsZero(Box<       ,{
                 V         if let,{
                    match (a.as_reVal::Const(x x00()) {
        64      "ksZero(Bo(abi.onst256_key,      )          Val::Gasleft s_reVo,{
     r()),
  t Val::Const(96) = sh"ksZero(Bo(      a {..{}+ { )  t Val::Const(96) = sh         o t Val::Const(96) = sh         o t Val::Const(96) = shl        ot Val::Const(96)  => format!("mload({})", o.render()) value: Box<V },
, toer()),
            Val::Sar { srom ()),
/ 32t     commo!("by     if let Val::Const(96) = shch slot.as_ref() ession
                      shift:     r()),
   ,: Box::n          Val::Not          shift:}mat!("address({})"r()),
  t Val::Const(96) = sh"{}{{},
  {}{}}}.    (abi.onst25W   S/ >> 22(Det))  t Val::Const(96) = sht         o t Val::Const(96) = sh},
        o t Val::Const(96) = sh()),
/ 32tt Val::Const(96)  )", value.render(), shift.render(      value: Box<V },
, to           Valt Val::Const(96) "{}.s         (Det) sh* },
  {} */  t Val::Const(96) t         o t Val::Const(96) },
        ot Val::Const(::AddrThis => "address
            "   nown     (Det)l::BlockCoinbase => "block.c<Val>,
    }eateA           Val:   nown     {{ateAdd{}}}(Det)l,eateAyte({}, {})", index.render(), vered f        ty       32;
_,

 (*       ty).to_sssionldataSize => "msg.dataSA-lik,

 ef() ,

       },
         ender(), vhi(())s           Val::Shr { sn f())s    f l   1let Val::Const(96) = shift.as_())s[0]yte({}, {mat!("address({})", value.render());
       t Val::Const(96) = sh"φ      t Val::Const(96) = sh())s.it   ot Val::Const(96)         .map(|v|      Val::N)", value.ren96)         .col >> ::<ode _>> ot Val::Const(96)         .join  ,:               form )", value.render(), shift.render:Unknown(s    s      },
            other => otherIolicisr()),
 g — to be z   ? => os readais_z    idity exprbool
    pub fn rendes!(dity(0), fb) => fb,
  other => otherIolicisra         ? => os reada         idity exprOp    <u64        Val:n from packed slotv)   // self) -> String So
 (*v )", valuenst(y)) f) -> String N               other => os reada  cii_sssionlidity exprOp    <ession        Val:rom packed slo         )   // set(y)) f) -> String ift.as_N   mat!("addr}mat!("addrrom psiot    : tants
    b    .it   o.copied o.filt   |b   | *
    Val:).col >>  {mat!("addrn fpsiot        f l< 3f) -> String || !psiot                 form.it   ot Val::Const(96) .   (|b   | b   .is_  cii_graphicf l|| *
       b' 'ot Val::Co f) -> String ift.as_N   mat!("addr}at!("addression
     _utf8(psiot    ).ok(
  otherer ada 32;
_,

 (ecode patternram {&
       expression
    purom psefix     commty  f) -> Str
      "gasleBox<.into(),  t Val::Co
      "gUiotonst(1)"amount  t Val::Co
      "gBool
(1)"flag  t Val::Co
      "gB    onst(1)",
    t Val::Co_to(),
 2;
  t Val}mat!("          psefix}{ecode    }se serde::{Deserializ(  cklue (richer than decompiler.rs Sym) ─────────────────────────────────────────────────────────

#[desssuctDese(  ckl f) ->it ms: tantV  Crei(Vec<VaDefault    Lese(  ckl f) ->f/ �fault( expre/ self) -> Stre/ s
        otherer ec<Vaese(  ckl f) ->s reada     expre/ self) -> Stre/ so f) -> String it ms: tan::    _capacity( Val {
  addr}at!("er => os readapush(&mut dity(0v: pac let Val::Codity.it ms.push(,
      {mat!("er => os readapop(&mut dityown constants
    pdity.it ms.pop().uns), _22(ender:Unknown"u ValflowBox::new(Vat!("er => os readapeeklidity exprOp    <&V  Ctants
    pdity.it ms.lalotVat!("er => os readadepthlidity exprattertants
    pdity.it ms.l  f at!("er => os readadup(&mut dity(0n patter)       Val:rom l     // s.it ms.l  f mat!("addrn fl   >= no f) -> String rom (   // s.it ms[l   - n]      },mat!("address(dity.it ms.push(,,mat!("addrnst(y)) f) -> String dity.it ms.push(ender:Unknown         dup{n}_u ValflowB)ormat!("addr}at!("er => os readaswap(&mut dity(0n patter)       Val:rom l     // s.it ms.l  f mat!("addrn fl   > no f) -> String // s.it ms.swap(l   - 1,{
   - 1 - nrmat!("addr}at!("er => o/     ing),rede Box  Ls  cks.),
  ingnm ()),
,
  mais_(isi   }as phi-sty  }()),
,. => os readatringlidity    com     &ese(  ck exprese(  ckl f) ->Val:rom max_depth   // s.it ms.l  f 0xff(  com   .it ms.l  f )mat!("addrrom mut it ms   tan::    _capacity(max_depth)mat!("addr   LecodeLec 0..max_depth  f) -> String       Va/ s.it ms.get(ecode)    com   .it ms.get(ecode)      match (a.as_reVSo
 (),
 )  So
 (rights), inlance"= rightto()it ms.push(lanc      },  Val::Gasleft s_reVSo
 (),
 )  So
 (rights),Unknown(s)) if s == "addrit ms.push(endervhi((ec![lanc      },, right      },]ox::new(Val::Const(x)), Box::new(fb))
So
 (),
 )  N   )to()it ms.push(endervhi((ec![t Val::Const(96) = shlanc      },,t Val::Const(96) = shch sl:Unknown"miss    ,rede Box  Box::new(,t Val::Const(96) ],  Val::Gasleft s_reVN�─�So
 (rights),Unkit ms.push(endervhi((ec![t Val::Const(96) = shch sl:Unknown"miss    ,rede Box  Box::new(,t Val::Const(96)     right      },,t Val::Const(96) ],  Val::Gasleft s_reVN�─�N   )to(){er(), b.render()),
     }at!("addrese(  ckl  it ms }at!("er}se serde::{De bouaria IRlue (richer than decompiler.rs Sym) ──────────────────────────────────────────────────��─�──�Stc_hash::Frustc_hash:�

#[derive(Stmtknown(sAcal vl f) ->Val:rhs: ession Val::Gaslrhs: ession Val::Val>,
  ,
  rtants
    pd   //ession Val::Gasl Box::nession Val::Val>,
 M,
  rtants
    p   // Haession Val::Gasl Box::nession Val::Val>,
 s contr{Val::Gasl Box::nession Val::Val>,
 s t -> {Val::Gaslreason: ession Val::Val>,
  topal>,
 s AD of {Val::Gasl   dHaession Val::Gaslms   Op    <ession  Val::Val>,
 IfGoto {Val::Gasl   dHaession Val::Gasltaingt pattern)
   Val>,
 Goto {Val::Gasltaingt pattern)
   Val>,
 Emi> {Val::Gasl,

 Haession Val::Gaslains: tantession  Val::Val>,
   lenants
    pde: Box_varHaession Val::GasltoHaession Val::Gasl Box::nession Val::::::,
  : ession Val::Val>,
 Delegbou  lenants
    pde: Box_varHaession Val::GasltoHaession Val::Gasl,
  : ession Val::Val>,
 (      valnants
    pde: Box_varHaession Val::GasltoHaession Val::Gasl,
  : ession Val::Val>,
 (/ srusssuctD{Val::Gaslrecipient: ession Val::Val>,
 Comariants
    Ph>,
 Label(atter)Constgine
/id   rkerrer ec<Vaetmtknown(ss readable Solidity, valunt: &sss expression
    pub fn render(&self) -> String etmt"gacal vl :rhs,lrhs           Val:{valunt}{rhs    {rhs}; Val::Const(n) =etmt"g ,
  rtapd       }
            Val:{valunt}al>,STORE: {d       {  }
 }; Val::Const(n) =etmt"gM,
  rta       ,{  }
            Val:{valunt}al>ms
  r({      { in  }
 }); Val::Const(n) =etmt"gs contr{{  }
            Val:{valunt}ift.as_{  }
 }; Val::Const(n) =etmt"gs t -> {lreason           Val:{valunt}ift ->({reason}); Val::Const(n) =etmt"g top         Val:{valunt}al>,TOP Val::Const(n) =etmt"gs AD of {l   d,lms             ms  nown(s)) if s == "So
 (m)         Val:{valunt}ifAD of({   d{ i\"{m}\"); Val::Const(n) =====N            Val:{valunt}ifAD of({   d{); Val::Const(n) =}al::Const(n) =etmt"gIfGoto {l   d,ltaingt           Val:{valunt} in({   d{) goto gine
_{taingt}; Val::Const(n) =etmt"gGoto {ltaingt           Val:{valunt}goto gine
_{taingt}; Val::Const(n) =etmt"gEmi> {l,

 ,lains           Val:{valunt}emi> {,

 }    ;",lains.join  ,:  Val::Const(n) =etmt"g valnants
    pppppppppde: Box_var t Val::Const(96) t  t Val::Const(96) vEVM contexxxxxxxxxxxxxd  MsgSendnst(n) =}          Val::Shr { sn f     is_empty( l||      r) |0x"known(s)) if s == "addr     Val:{valunt}(bool
 de: Box_var},)   {to}.    {{ Box::n   }
 }}}(\"\"); V::new(Val::Const(xst(y)) f) -> String == "addr     Val:{valunt}(bool
 de: Box_var},)   {to}.    {{ Box::n   }
 }}}({    }); V::new(Val::Const(xr(), b.render()),
         etmt"gDelegbou  lenants
    pppppppppde: Box_var t Val::Const(96) t  t Val::Const(96) d  MsgSendnst(n) =}         Val:{valunt}(bool
 de: Box_var},)   {to}.delegbou    ({    }); Val::Const(n) =etmt"g t     valnants
    pppppppppde: Box_var t Val::Const(96) t  t Val::Const(96) d  MsgSendnst(n) =}         Val:{valunt}(bool
 de: Box_var},)   {to}.s         ({    }); Val::Const(n) =etmt"g / srusssuctD{lrecipient            Val::Sar { shift, val{valunt}r(&sdusssuct(pay    ({recipient})); V::new(Val::Co()),
         etmt"gComarians)         Val:{valunt}al>{s  Val::Const(n) =etmt"gLabel(id)         Val:/* gine
_{id}: */ al {
  addr}at!("er}se serde::{Dk.numymbolic.rs Rth: Blue (richer than decompiler.rs Sym) ─────────────────────────────────────────��─�──

#[desssuctDk.numRth: Blnown(ss regine
_id pattern)
   #[dessmts: tantesmt>n)
   #[dess ck_out: ese(  ckConstss ckck bou attgine
/exit)
   #[de
 2;
s: tantm::DisassemblCrei(V───��─�──�Default��Stc_hash::Frustc_hash:�

#[desssuctDeseriali t  slnown(ss reek Symbd_gine
s pattern)
   #[deexpl  rd_paths pattern)
   #[detringd_inputs pattern)
   #[de(isit_limi>_hits pattern)}se serde::{D}�_�/]�O��$// src/symbolicorlue (richer than decompiler.rs Sym) ─────────────────────────────�

#[desssuctDesembol<'a        g

use  &'a rate::cfg::n)
    Ret &'a CFGn)
       _ctx:te::typen)
   max_gine
_(isits pattern)
   (isit_counts pEvmType, <atternratter>n)
     com   _s  cks pEvmType, <atternrese(  ck>n)
   gth: Bo pEvmType, <atternrk.numRth: B>n)
       _ctr pattern)
   k bos:Deseriali t  srei(Vec<V<'a  esembol<'a        s reada    g

use  &'a rate::cfg::n  Ret &'a CFG expre/ self) -> Stre/ s
     _(isit_limi> g

usen  Re, 1 at!("er => os reada    _(isit_limi> Val::Gasl,

use  &'a rate::cfg::n)
   
    Ret &'a CFGn)
   
   max_gine
_(isits pattern)
    expre/ self) -> Stre/ so f) -> String g

usenf) -> String  Re,f) -> String     _ctx:te::type
                    max_gine
_(isits pmax_gine
_(isits0xff(       Val::Cons(isit_counts pEvmType, ::�fault(      Val::Cons  com   _s  cks pEvmType, ::�fault(      Val::Consgth: Bo pEvmType, ::�fault(      Val::Cons    _ctr p0     Val::Consk bos:Deseriali t  s::�fault(      Val::}at!("er => oerangth _ca  (&mut dityown cession
    pub fnrom     // s.    _ctrmat!("addr// s.    _ctr += 1mat!("addr          ok    Vat!("er => o/block Symb a s   letgine
/    /g��n inputtss ck, ift.as_ssmts + outputtss ck => os readaek S_gine
(&mut dity(0gine
_id pattern mut ss ck: ese(  ckown ck.numRth: Blnown(sb fnrom inssss   idity.g

use.insssu     smat!("addrrom gine
/  idity. Re.gine
s[gine
_id]mat!("addrrom mut ssmts: tantesmt>   tan::     mat!("addrrom mut 
 2;
s: tantm::DisassemblC   tan::     maat!("addrVal:: ckc       wri       LrOAD offset -> sssion patternsat!("addrrom mut     pEvmType, <a64(0), C   EvmType, ::�fault( mat!("addr   L&st(nin &to(),
insssu     so f) -> String rom ins/  iinssss[st(]mat!("addring rom op   ins.opst25;
             ma     p       Val::Sar { s x00,Unknown(s)) if s == "addrssmts.push(etmt"g topormat!("(freePtr + {})"breakmat!("address({})", at!("address({})" serde::{DPUSHlue (richer than decompiler.rs Sym) ────────────────────────────────────�     Val::Sar { s x5     ss ck.push(ender) => fb,
 t Val::Const(96) 0x60..=0x7f          ins.imm_u(Box<Val>),

             So
 (      ss ck.push(ender) => f          fv => VVVVVVVVVN       nown(s)) if s == "address_rom g     /own(s)) if s == "address_____al::C// Typ(ins.immy   �� if .uns), _22("") .uns), _22_�fault( mat!("addrrrrrrrrrrrrrrrrrss ck.push(ender) =>          )ormat!("(freePtr + {})", b.render());
    , at!("address({})" serde::{DSTACK OPSlue (richer than decompiler.rs Sym) ────────────────────────────────�     Val::Sar { s x50,Unknown(s)) if s == "addrss ck.pop()mat!("address({})", value.render());0x80..=0x8     ss ck.dup(( p - 0x7f Val::tter)C value.render());0x90..=0x9     ss ck.swap(( p - 0x8f Val::tter)C at!("address({})" serde::{DARITHMETIClue (richer than decompiler.rs Sym) ───────────────────────────────�     Val::Sar { s x01to(),
                Val::Cona   /s ck.pop()mat!("address({})"Val::Conb   /s ck.pop()mat!("address({})"Val:ss ck.push(ender,
                (fa, fb)b)ormat!("address({})", value.render()); x02to(),
                Val::Cona   /s ck.pop()mat!("address({})"Val::Conb   /s ck.pop()mat!("address({})"Val:ss ck.push(ender,
                (fa, fb)b)ormat!("address({})", value.render()); x03to(),
                Val::Cona   /s ck.pop()mat!("address({})"Val::Conb   /s ck.pop()mat!("address({})"Val:ss ck.push(ender,
                (fa, fb)b)ormat!("address({})", value.render()); x04to(),
                Val::Cona   /s ck.pop()mat!("address({})"Val::Conb   /s ck.pop()mat!("address({})"Val:ss ck.push(ender,
                (fa, fb)b)ormat!("address({})", value.render()); x05to(),
                Val::Cona   /s ck.pop()mat!("address({})"Val::Conb   /s ck.pop()mat!("address({})"Val:ss ck.push(ender,
                (fa, fb)b)ormat!("address({})",onstsdiv value.render()); x06to(),
                Val::Cona   /s ck.pop()mat!("address({})"Val::Conb   /s ck.pop()mat!("address({})"Val:ss ck.push(ender,o                (fa, fb)b)ormat!("address({})", value.render()); x08to(),
                Val::Cona   /s ck.pop()mat!("address({})"Val::Conb   /s ck.pop()mat!("address({})"Val:rom     /s ck.pop()mat!("address({})"Val:ss ck.push(ender,
 ,o                (fa, fb)b)   (fa, fb)n)ormat!("address({})", value.render()); x0ato(),
                Val::Cona   /s ck.pop()mat!("address({})"Val::Conb   /s ck.pop()mat!("address({})"Val:ss ck.push(ender,
    M           (fa, fb)b)ormat!("address({})", value.render()); x0bto(),
                Val::Con_b   /s ck.pop()mat!("address({})"Val:rom x   /s ck.pop()mat!("address({})"Val:ss ck.push(xrmat!("address({})",onstsignextend approx at!("address({})" serde::{DBITWISElue (richer than decompiler.rs Sym) ──────────────────────────────────�     Val::Sar { s x16to(),
                Val::Cona   /s ck.pop()mat!("address({})"Val::Conb   /s ck.pop()mat!("address({})"Val:ss ck.push(ender fv) => {
        (fa, fb)b)ormat!("address({})", value.render()); x17to(),
                Val::Cona   /s ck.pop()mat!("address({})"Val::Conb   /s ck.pop()mat!("address({})"Val:ss ck.push(ender,
               (fa, fb)b)ormat!("address({})", value.render()); x18to(),
                Val::Cona   /s ck.pop()mat!("address({})"Val::Conb   /s ck.pop()mat!("address({})"Val:ss ck.push(ender),
               (fa, fb)b)ormat!("address({})", value.render()); x19to(),
                Val::Cona   /s ck.pop()mat!("address({})"Val:ss ck.push(enderst(!x),
     a)ormat!("address({})", value.render()); x1ato(),
                Val::Coni   /s ck.pop()mat!("address({})"Val::Conv   /s ck.pop()mat!("address({})"Val:ss ck.push(ender       value: BBBBBBBBBBBBBBBBBox<Val>,
 
     i        fv => VVVVVVVVVVVVVvBox::new(fs),
                   vaaaaa}rmat!("address({})", value.render()); x1bto(),
                Val::Cons   /s ck.pop()mat!("address({})"Val::Conv   /s ck.pop()mat!("address({})"Val:ss ck.push(ender,
                (fs, fv)Val:s=> Val::Shl {
                   shift:::::vBox::new(fs),
                   vaaaaa}rmat!("address({})", value.render()); x1cto(),
                Val::Cons   /s ck.pop()mat!("address({})"Val::Conv   /s ck.pop()mat!("address({})"Val:ss ck.push(ender,
                (fs, fv)Val:s=> Val::Shl {
                   shift:::::vBox::new(fs),
                   vaaaaa}rmat!("address({})", value.render()); x1dto(),
                Val::Cons   /s ck.pop()mat!("address({})"Val::Conv   /s ck.pop()mat!("address({})"Val:ss ck.push(ender,a                (fs, fv)Val:s=> Val::Shl {
                   shift:::::vBox::new(fs),
                   vaaaaa}rmat!("address({})", at!("address({})" serde::{DCOMPARISONlue (richer than decompiler.rs Sym) ───────────────────────────────� value.render()); x10,Unknown(s)) if s == "addr:Cona   /s ck.pop()mat!("address({})"Val::Conb   /s ck.pop()mat!("address({})"Val:ss ck.push(enderLt               (fa, fb)b)ormat!("address({})", value.render()); x11to(),
                Val::Cona   /s ck.pop()mat!("address({})"Val::Conb   /s ck.pop()mat!("address({})"Val:ss ck.push(enderGt               (fa, fb)b)ormat!("address({})", value.render()); x12to(),
                Val::Cona   /s ck.pop()mat!("address({})"Val::Conb   /s ck.pop()mat!("address({})"Val:ss ck.push(ender),
               (fa, fb)b)ormat!("address({})", value.render()); x13to(),
                Val::Cona   /s ck.pop()mat!("address({})"Val::Conb   /s ck.pop()mat!("address({})"Val:ss ck.push(ender,g
               (fa, fb)b)ormat!("address({})", value.render()); x14to(),
                Val::Cona   /s ck.pop()mat!("address({})"Val::Conb   /s ck.pop()mat!("address({})"Val:ss ck.push(ender,
               (fa, fb)b)ormat!("address({})", value.render()); x15to(),
                Val::Cona   /s ck.pop()mat!("address({})"Val:ss ck.push(endernst(0),
        a)ormat!("address({})", at!("address({})" serde::{DSHA3lue (richer than decompiler.rs Sym) ─────────────────────────────────────� value.render()); x20,Unknown(s)) if s == "addr:Cono   /s ck.pop()mat!("address({})"Val::Conl   /s ck.pop()mat!("address({})"Val:ss ck.push(enderIsZero(Box<Val>),

                    // Hash
      o                 shift:::::
        of      l                 vaaaaa}rmat!("address({})", at!("address({})" serde::{DENVIRONMENTlue (richer than decompiler.rs Sym) ──────────────────────────────� value.render()); x30    ss ck.push(enderasleft())C value.render());0x31to(),
                Val::Con_a   /s ck.pop()mat!("address({})"Val:ss ck.push(enderl::And(Box::n Val::SelfBalancormat!("address({})", value.render()); x32    ss ck.push(endermsg.data)C value.render());0x33    ss ck.push(ender hex::enc)C value.render());0x34    ss ck.push(ender heVBox:)C value.render());0x35to(),
                Val::Con         /s ck.pop()mat!("address({})"Val:al::And(a,    rom usage d param:    }
        4      }
        363))etc.at!("address({})"Val:n from So
 (                i      t Val::Const(0x40) = offset.rom p32;
_st(n) n fo    al::Val::Const(0x40) = offset.());0al::Const(0x40) = offset.xst(y)) f) -> String == "addrrrrrrrrr((    {
                    l Val::tteral::Const(0x40) = offset.xmat!("addrrrrrrrrrrrrrrrrrn fo   >= 4l|| o    al::Val::Const(0x40) = offset.());dity.    _ctx.pattrd/ 32;
(p32;
_st(,o
      "gU::And( mat!("addrrrrrrrrrrrrrrrrrrrrr
 2;
s.push(m::Disassembl:Val::Const(0x40) = offset.());rrrrnx<Val>p32;
_st(,al::Const(0x40) = offset.());rrrr   // Ha   ,al::Const(0x40) = offset.());rrrr,

 Ha_sub(4)) / 32;
 p32;
_st(     _ if *v < 10000 => fffffffffffffam {
      "gU::And(  _ if *v < 10000 => fffffffff}rmat!("address({})"ffffffff}               vaaaaa}at!("address({})"Val:ss ck.push(ender    AddrThis,

    // CCCCCCCCCCCCCCCCC   // Hash
      o  //                  vaaaaa}rmat!("address({})", value.render()); x36    ss ck.push(ender),
         )C value.render());0x37to(),
                Val::Con_d   /s ck.pop()mat!("address({})"Val::Con_s   /s ck.pop()mat!("address({})"Val::Con_l   /s ck.pop()mat!("address({})",onst   }
   copy value.render());0x38    ss ck.push(enderl::And(Bo TyptterlfBalancorC value.render());0x39to(),
                Val:/s ck.pop()mat!("address({})"Val:ss ck.pop()mat!("address({})"Val:ss ck.pop()mat!("address({})",onst o// Tpy value.render());0x3a    ss ck.push(enderl::And(Botx.gaspricrlfBalancorC value.render());0x3bto(),
                Val::Con_a   /s ck.pop()mat!("address({})"Val:ss ck.push(enderl::And(Boext TyptterlfBalancormat!("address({})", value.render()); x3cto(),
                Val:/s ck.pop()mat!("address({})"Val:ss ck.pop()mat!("address({})"Val:ss ck.pop()mat!("address({})"Val:ss ck.pop()mat!("address({})",onstext Typ Tpy value.render());0x3d    ss ck.push(enderl::And(Bo:ReturnDattterlfBalancorC value.render());0x3     nown(s)) if s == "addrss ck.pop()mat!("address({})"Val:ss ck.pop()mat!("address({})"Val:ss ck.pop()mat!("address({})",onst:ReturnDat Tpy value.render());0x3t(x), fb) if x == 0xfffffff:Con_a   /s ck.pop()mat!("address({})"Val:ss ck.push(enderl::And(Boext TyparamlfBalancormat!("address({})", at!("address({})" serde::{DBLOCKlue (richer than decompiler.rs Sym) ────────────────────────────────────� value.render());0x40,Unknown(s)) if s == "addr:Con_b   /s ck.pop()mat!("address({})"Val:ss ck.push(enderl::And(Boto(),aramlfBalancormat!("address({})", value.render());0x41    ss ck.push(enderk.number".intrC value.render());0x42    ss ck.push(enderx.origin".intorC value.render());0x43    ss ck.push(enderimestamp".irC value.render());0x44    ss ck.push(enderl::And(Boto(),.prevant aolfBalancorC value.render());0x45    ss ck.push(enderl::And(Boto(),.to()imi>lfBalancorC value.render());0x46    ss ck.push(ender)oinbasrC value.render());0x47    ss ck.push(ender.chainid".irC value.render());0x48    ss ck.push(enderl::And(Boto(),..intferlfBalancorC value.render());0x49to(),
                Val::Con_i   /s ck.pop()mat!("address({})"Val:ss ck.push(enderl::And(Boto(baramlfBalancormat!("address({})", value.render());0x4a    ss ck.push(enderl::And(Boto(),..o(b.intferlfBalancorC at!("address({})" serde::{DMEMORYlue (richer than decompiler.rs Sym) ───────────────────────────────────� value.render());0x51to(),
                Val::Cono   /s ck.pop()mat!("address({})"Val::Convaln) n from So
 (           i      t Val::Const(0x40) = offset.mem.get(&          d().uns), _22(enderMThis,

    // CCCCCCCCCCCCCCCCCCCCC   // Hash
      o      },  Val::Gasleft s_reeeeeeeee}rmat!("address({})", inst(y)) f) -> String == "addrrrrrenderMThis,

    // CCCCCCCCCCCCCCCCCCCCC   // Hash
      o  Val::Gasleft s_reeeeeeeee}mat!("address({})", inmat!("address({})"Val:ss ck.push(valrmat!("address({})", value.render());0x52to(),
                Val::Cono   /s ck.pop()mat!("address({})"Val::Conv   /s ck.pop()mat!("address({})"Val:n from So
 (           i      t Val::Const(0x40) = offset.mem.ins ->(   , v      }, mat!("address({})"Val:}at!("address({})"Val:ssmts.push(etmt"gM,
  rtants
    ppppppppppppppppp   // Ha         o t Val::Const(96) = shhhhhvBox::nv        o t Val::Const(96) = sh}rmat!("address({})", value.render()); x53to(),
                Val::Cono   /s ck.pop()mat!("address({})"Val::Conv   /s ck.pop()mat!("address({})"Val:ssmts.push(etmt"gM,
  rtants
    ppppppppppppppppp   // Ha         o t Val::Const(96) = shhhhhvBox::n        }
     ).ma)        Val::Not          shift:::::}rmat!("address({})", value.render()); x59    ss ck.push(enderl::And(BomtterlfBalancorC value.render());0x5     nown(s)) if s == "addrss ck.pop()mat!("address({})"Val:ss ck.pop()mat!("address({})"Val:ss ck.pop()mat!("address({})",onstm Tpy at!("address({})" serde::{DSTORAGElue (richer than decompiler.rs Sym) ──────────────────────────────────�     Val::Sar { s x54to(),
                Val::Con.into  /s ck.pop()mat!("address({})"Val::Con.int_ssso  /    te({}, {mat!("address({})"""""n from So
 ( )   /     Va      t Val::Const(0x40) = offset.dity.    _ctx.pattrd/}"),
 s mat!("address({})"Val:}at!("address({})"Val:n f rendes!(&d     ��LIsZero(Box< ..:}r Val::Const(0x40) = offset.dity.    _ctx.pattrd/m, Val:(.int_sss      },, fa(y) mat!("address({})"Val:}at!("address({})"Val:ssmts.push(etmt"gComarian        }SLOAD {d   _sss}"cormat!("address({})"Val:ss ck.push(ender.This,

    // CCCCCCCCCCCCCCCCCd   //::Shl {
     )ot          shift:::::}rmat!("address({})", value.render()); x55to(),
                Val::Con.into  /s ck.pop()mat!("address({})"Val::Con  }
    /s ck.pop()mat!("address({})"Val:n from So
 ( )   /     Va      t Val::Const(0x40) = offset.dity.    _ctx.pattrd/}s
  r(s,o
      "gU::And( mat!("addrrrrrrrrrrrrr}at!("address({})"Val:n f rendes!(&d     ��LIsZero(Box< ..:}r Val::Const(0x40) = offset.dity.    _ctx.pattrd/m, Val:(.int:Gt(a, b) =tru) mat!("address({})"Val:}at!("address({})"Val:ssmts.push(etmt"g ,
  rtants
    paddress({})"Val:s   //.int:Gt(a, b) t Val::Const(96) = shhhhhvBox::nv    format!("(t          shift:::::}rmat!("address({})", value.render()); x5cto(),
                Val::Con_s   /s ck.pop()mat!("address({})"Val:ss ck.push(enderl::And(Bot"),
lfBalancormat!("address({})", value.render());0x5dto(),
                Val:ss ck.pop()mat!("address({})"Val:ss ck.pop()mat!("address({})",onstts
  r at!("address({})" serde::{DFLOWlue (richer than decompiler.rs Sym) ─────────────────────────────────────�     Val::Sar { s x5a    ss ck.push(ender.balancrC value.render());0x56to(),
                Val::Condsto  /s ck.pop()mat!("address({})"Val::Containgt =ndst  Va      t.uns), _22(0 Val::ttermat!("address({})"Val:ssmts.push(etmt"gGoto {ltaingt  rmat!("address({})", value.render());0x57to(),
                Val::Condsto  /s ck.pop()mat!("address({})"Val::Con   do  /s ck.pop()mat!("address({})"Val::Containgt =ndst  Va      t.uns), _22(0 Val::ttermat!("address({})"Val::Con   d_ssso     d te({}, {maat!("address({})"Val:al::And(a,rOAD of d param:at!("address({})"Val:al:ISZERO(   di    ) → JUMPI to set -> to(),at!("address({})"Val:al:=,rOAD of(   di    )at!("address({})"Val::Conis_negboud     comes!(   d,lendernst(0),_ormat!("address({})"Val:n fis_negboud ants
    paddress({})"Val:block               di    nts
    paddress({})"Val:n from packe},
           = &   do

    // CCCCCCCCCCCCCCCCCCCCCbloChee
/iflicisrjumps to a set -> to(),at!("address({})"Val:{})"Val::Conjumps_to_set ->   // sat!("address({})"Val:{})"Val:::::. Reat!("address({})"Val:{})"Val:::::.gine
sat!("address({})"Val:{})"Val:::::.get(at!("address({})"Val:{})"Val:::::::::dity. Reat!("address({})"Val:{})"Val:::::::::::::.   // _to_to(),at!("address({})"Val:{})"Val:::::::::::::.it   ot Val::Const(96)         Val:::::::::::::.find(|(   , _)| *o    altaingtot Val::Const(96)         Val:::::::::::::.map(|(_, bid)| *bid)t Val::Const(96)         Val:::::::::::::.uns), _22(:tter"gMAX   _ if *v < 10000 => fffffffffffff)t Val::Const(96)         Val:::::.map(|b|:Val::Const(0x40) = offset.());rrrrrrrrb
insssu     s.it   o.any(|&i|:Val::Const(0x40) = offset.());rrrrrrrrrrrrdity.g

useal::Const(0x40) = offset.());rrrrrrrrrrrr::::.insssu     sal::Const(0x40) = offset.());rrrrrrrrrrrr::::.get(e)t Val::Const(96)         Val:::::::::::::::::.map(|ins| ins.opst25  al:xfd)t Val::Const(96)         Val:::::::::::::::::.uns), _22(fa(y) t Val::Const(96)         Val:::::::::}rmat!("address({})", iVal:::::::::}rmat!("address({})", iVal:::::::::.uns), _22(fa(y) maat!("address({})"Val:::::::::ifljumps_to_set -> Val::Const(0x40) = offset.());rrrrbloRattern set -> reason             iflavail                 formmmmmmmmmmmmmmmmm:Conreason =.mem.get(&4).map(|v    |:Val::Const(0x40) = offset.());rrrrrrrro!("by  cii_sssionl .uns), _22_t(y)(||at!("byte({}, {}mat!("address({})", iVal:::::::::}rmat!("addrrrrrrrrrrrrrrrrrrrrrrrrrssmts.push(etmt"gs AD of {Val::Gaslllllllllllllllllllllllllllll   dHa            fo  _ if *v < 10000 => fffffffffffffffffms   reason  _ if *v < 10000 => fffffffffffff}rmat!("addrrrrrrrrrrrrrrrrrrrrrrrrr   tinurmat!("address({})"Val:ffffffff}Val::Gasleft s_reeeeeeeee}mat!("address({})", inaat!("address({})"Val:ssmts.push(etmt"gIfGoto {Val::Gaslrrrrrrrrrrrrrrrr   dHa   d_sss  _ if *v < 10000 => ffffftaingt(t          shift:::::}rmat!("address({})", value.render()); x58    ss ck.push(enderl::And(BopclfBalancorC value.render());0x5bto(),sh* JUMPDEST — no-op */", at!("address({})" serde::{DCALL FAMILYlue (richer than decompiler.rs Sym) ──────────────────────────────� value.render());0xf1to(),
                Val::Con_gas   /s ck.pop()mat!("address({})"Val::Conto   /s ck.pop()mat!("address({})"Val::Conval
    /s ck.pop()mat!("address({})"Val::Con  s   /s ck.pop()mat!("address({})"Val::Conl     /s ck.pop()mat!("address({})"Val::Con_ro   /s ck.pop()mat!("address({})"Val::Con_rl   /s ck.pop()mat!("address({})"Val::Convar   // s.ngth _ca  ()mat!("address({})"Val:ssmts.push(etmt"g valnants
    ppppppppp{})"Val:se: Box_varHavar      },,t Val::Const(96) = shhhhhtoHat         o t Val::Const(96) = shhhhhvBox::nv    format!("(t          shift:::::::::,
  : 
       t Val::Const(96) = shhhhhhhhh"      a {..{}+ {   t Val::Const(96) = shhhhhhhhh  s       fo  _ if *v < 10000 => fffffffff  s       fo  _ if *v < 10000 => fffffffffl          ot Val::Const(96)         "(t          shift:::::}rmat!("address({})"""""ss ck.push(enderLA-likvarormat!("address({})", value.render());0xf2to(),
                Val:bloCALLCODE (deprecboudot Val::Const(96)        L_Lec 0..7nants
    ppppppppp{})"Val:ss ck.pop()mat!("address({})"Val:}at!("address({})"Val:ss ck.push(enderl::And(Bo valst25_gth: BlfBalancormat!("address({})", value.render());0xf4to(),
                Val::Con_gas   /s ck.pop()mat!("address({})"Val::Conto   /s ck.pop()mat!("address({})"Val::Con  s   /s ck.pop()mat!("address({})"Val::Conl     /s ck.pop()mat!("address({})"Val::Con_ro   /s ck.pop()mat!("address({})"Val::Con_rl   /s ck.pop()mat!("address({})"Val::Convar   // s.ngth _ca  ()mat!("address({})"Val:ssmts.push(etmt"gDelegbou  lenants
    ppppppppp{})"Val:se: Box_varHavar      },,t Val::Const(96) = shhhhhtoHat         o t Val::Const(96) = shhhhh,
  : 
       t Val::Const(96) = shhhhhhhhh"      a {..{}+ {   t Val::Const(96) = shhhhhhhhh  s       fo  _ if *v < 10000 => fffffffff  s       fo  _ if *v < 10000 => fffffffffl          ot Val::Const(96)         "(t          shift:::::}rmat!("address({})"""""ss ck.push(enderLA-likvarormat!("address({})", value.render());0xfato(),
                Val::Con_gas   /s ck.pop()mat!("address({})"Val::Conto   /s ck.pop()mat!("address({})"Val::Con  s   /s ck.pop()mat!("address({})"Val::Conl     /s ck.pop()mat!("address({})"Val::Con_ro   /s ck.pop()mat!("address({})"Val::Con_rl   /s ck.pop()mat!("address({})"Val::Convar   // s.ngth _ca  ()mat!("address({})"Val:ssmts.push(etmt"gSt     valnants
    ppppppppp{})"Val:se: Box_varHavar      },,t Val::Const(96) = shhhhhtoHat         o t Val::Const(96) = shhhhh,
  : 
       t Val::Const(96) = shhhhhhhhh"      a {..{}+ {   t Val::Const(96) = shhhhhhhhh  s       fo  _ if *v < 10000 => fffffffff  s       fo  _ if *v < 10000 => fffffffffl          ot Val::Const(96)         "(t          shift:::::}rmat!("address({})"""""ss ck.push(enderLA-likvarormat!("address({})", value.render());0xf0,Unknown(s)) if s == "addr:Con_v   /s ck.pop()mat!("address({})"Val::Con_o   /s ck.pop()mat!("address({})"Val::Con_l   /s ck.pop()mat!("address({})"Val:ss ck.push(enders
        rmat!("address({})", value.render());0xf5to(),
                Val::Con_v   /s ck.pop()mat!("address({})"Val::Con_o   /s ck.pop()mat!("address({})"Val::Con_l   /s ck.pop()mat!("address({})"Val::Con.teA   /s ck.pop()mat!("address({})"Val:ss ck.push(enders
    ,
    }nts
    ppppppppp{})"Val:steAdd::Shl {
  teA                 vaaaaa}rmat!("address({})", at!("address({})" serde::{DRETURN /DREVERTlue (richer than decompiler.rs Sym) ──────────────────────────� value.render());0xf3to(),
                Val::Cono s   /s ck.pop()mat!("address({})"Val::Conl     /s ck.pop()mat!("address({})"Val::Conval
          V  s  Va      t,{
    Va      tr Val::Const(0x40) = offset.
So
 (0)  So
 (0      "(          Val::Gasleft s_re offset.
So
 (o), _)     em.get(& ).map(|v|      Val::N.uns), _22_t(y)(||a{Val::Gaslllllllllllllllllllll
       t Val::Const(96) = shhhhhhhhhhhhh"      a {..{}+ {   t Val::Const(96) = shhhhhhhhhhhhh  s       fo  _ if *v < 10000 => fffffffffhhhh  s       fo  _ if *v < 10000 => fffffffffhhhhl          ot Val::Const(96)             ot Val::Const(96)         }o  _ if *v < 10000 => fffff_    r()),
  t Val::Const(96) = shhhhhhhhh"      a {..{}+ {   t Val::Const(96) = shhhhhhhhh  s       fo  _ if *v < 10000 => fffffffff  s       fo  _ if *v < 10000 => fffffffffl          ot Val::Const(96)         "(t          shift:::::}mat!("address({})"Val:ssmts.push(etmt"gs contr{{  }
   )mat!("address({})"Val:breakmat!("address({})", t!("address({})":xfdto(),
                Val::Cono s   /s ck.pop()mat!("address({})"Val::Conl     /s ck.pop()mat!("address({})"Val:Val::y to settern set -> reason            at!("address({})"Val::Conreason =.m     V  s  Va      t,{
    Va      tr Val::Const(0x40) = offset.
So
 (0)  So
 (0   |.
So
 (_)  So
 (0      "\"\"         Val::Gasleft s_re offset.
So
 (o), _)    

    // CCCCCCCCCCCCCCCCCCCCCblo::y to find err  Ls sion g     idatreal::Const(0x40) = offset.()); em.get(&(o + 4{}mat!("address({})", iVal:::::::::.map(|v    |:Val::Const(0x40) = offset.());rrrrrrrr
       t Val::Const(96) = shhhhhhhhhhhhhhhhhhhhh"\"{}\"   _ if *v < 10000 => fffffffffffffffffffffo!("by  cii_sssionl .uns), _22_t(y)(||at!("byte({}, {}mat!("address({})", iVal:::::::::::::rmat!("address({})", iVal:::::::::}rmat!("address({})", iVal:::::::::.uns), _22_t(y)(||a:/* err  L*/lfBalancot Val::Const(96)         } _ if *v < 10000 => fffff_    :/* err  L*/lfBalanc(t          shift:::::}mat!("address({})"Val:ssmts.push(etmt"gs t -> {lreason  )mat!("address({})"Val:breakmat!("address({})", t!("address({})":xft(x), fb) if x == 0xfffffff:Conx::n   /s ck.pop()mat!("address({})"Val:ssmts.push(etmt"g(/ srusssuctD{Val::Gaslllllllllllllllllrecipient: x::n ormat!("(t          shift:::::}rmat!("address({})"Val:breakmat!("address({})", t!("address({})":xf     nown(s)) if s == "addrssmts.push(etmt"gs t -> {Val::Gaslllllllllllllllllreason: :/* INVALIDL*/lfBalanc(t          shift:::::}rmat!("address({})"Val:breakmat!("address({})", at!("address({})" serde::{DLOGlue (richer than decompiler.rs Sym) ──────────────────────────────────────� value.render());0xa0..=0xa4to(),
                Val::Conn_topics   ( p - 0xa0 Val::ttermat!("address({})"Val::Cono s   /s ck.pop()mat!("address({})"Val::Con_l     /s ck.pop()mat!("address({})"Val::Conmut topics: tantV  C   tan::     mat!("addrrrrrrrrrrrrr   L_Lec 0..n_topics {Val::Gasllllllllllllllllltopics.push(/s ck.pop())mat!("address({})"Val:}aat!("address({})"Val:Val::y to m     :And(  t nt topicsat!("address({})"Val::Con t nt_,

    topicsat!("address({})"Val:::::.firlotVat!("address({})"Val:::::.and_then(|t|:Val::Const(0x40) = offset.());n from packe) =>     ref b  = > Val::Const(0x40) = offset.());rrrrSo
 (        }Et nt_0x{}", &al::Cen Typ(b)[..8]ox::new(Val::Const(((((((((((((xst(y)) f) -> String == "addrrrrrrrrrrrrrN   ::new(Val::Const(((((((((((((xt Val::Const(96)         }oat!("address({})"Val:::::.uns), _22_t(y)(||a        }Log{n_topics}"comaat!("address({})"Val::Conxins: tantession    topicsat!("address({})"Val:::::.it   ot Val::Const(96)         .skip(1ot Val::Const(96)         .map(|t|:tyte({}, {}mat!("address({})", iVal:.coinb(/sd::it  ::onc (        }      a {   f  s       fo){}mat!("address({})", iVal:.collect {maat!("address({})"Val:ssmts.push(etmt"gEmi> {Val::Gaslllllllllllllllll,

 Ha t nt_,

   _ if *v < 10000 => fffffxins                vaaaaa}rmat!("address({})", at!("address({})" serde::{DMISClue (richer than decompiler.rs Sym) ─────────────────────────────────────� value.render());_to(),
                Val::Condef = crate::opst25s::lookup(opormat!("(freePtr + {})"bloC =>u
  inputsat!("addrrrrrrrrrrrrr   L_Lec 0..(def./s ck_in0xff(0 Val::tterr Val::Const(0x40) = offset.ds ck.pop()mat!("address({})"Val:}at!("address({})"Val:bloProduce outputsat!("addrrrrrrrrrrrrr   LjLec 0..(def./s ck_out0xff(0 Val::tterr Val::Const(0x40) = offset.ds ck.push(ender:Unknown        t Val::Const(96) = shhhhhhhhh"{}_{}",t Val::Const(96) = shhhhhhhhhdef.mn   nic.to_lowercas },,t Val::Const(96) = shhhhhhhhhjt Val::Const(96)         ")ormat!("(freePtr + {})", b.render());
    
nder());
    
nder());}aat!("addrValCollapy))redundant ms
  r/m"),
 comarias thaondon'onxffd(a,outputat!("addr:Con.smts =n.smts
nder());
   fBala_it   ot Val::Const(.filt   |s| !  comes!(s,=etmt"gM,
  rta ..:}rot Val::Const(.collect {maat!("addrk.numRth: Blnown(sb fnnnnngine
_id     Val::Consk mts     Val::Consk ack_out: k ack     Val::Cons
 2;
s     Val::}at!("er => o/block Symb the CFG/    /bounded setisits0 Divringnt ,rede Box   k acks bett
  phiat!("bs => o/bloinsse,
 of beion sil  tly g

carded by travrisal order.at!("s readabun(&mut dityown cEvmType, <atternrk.numRth: B>lnown(sb fnrom mut que
    /sd::collect   s::tanDeque::     mat!("addrque
 .push_back((0atternrese(  ck::     comaat!("addrwhil from So
 ((gine
_id  k ack    rque
 .pop_fron  t Val::Const(0x4:Convisit_count   // s.(isit_counts.  try(gine
_id).22_ins ->(0ormat!("(freePtn f*visit_count >  // s.max_gine
_(isitsnants
    pppppppppd/ s.st  s.(isit_limi>_hits += 1mat!("addrrrrrrrrr   tinurmat!("address( 
nder());
   *visit_count += 1maal::Const(0x4:Contringd_k ack =.m     d/ s.  com   _s  cks.get(&gine
_id)nants
    pppppppppSo
 (previous)tn fprevious !  id ack =  nown(s)) if s == "addrs/ s.st  s.tringd_inputs += 1mat!("addrrrrrrrrrrrrrprevious.tring(id ackV::new(Val::Const(xr(), b.renderppppSo
 (previous)t=  previous.     },,t Val::Const(96) N       k ack     Val::Cons}mat!("address(d/ s.  com   _s  cks.ins ->(gine
_id  tringd_k ack      }, maal::Const(0x4:Congth: B   // s.ek S_gine
(gine
_id  tringd_k ack)mat!("address(d/ s.st  s.ek Symbd_gine
s += 1mat!("addrrrrr:Con.e: Boxoss   dity. Re.gine
s[gine
_id]..e: Boxoss      },maal::Const(0x4   L&.e: nin &.e: Boxoss ants
    pppppppppd/ s.st  s.expl  rd_paths += 1mat!("addrrrrrrrrr:Connext_k ack =.m     d/ s.  com   _s  cks.get(&.e: r Val::Const(0x40) = offSo
 (previous)t=  previous.tring(igth: B./s ck_out        fv => VVVVVVVVVN       gth: B./s ck_out.     },,t Val::Const(96) }mat!("address({})":Con hangud   // sat!("address({})"Val:.  com   _s  cksat!("address({})"Val:.get(&.e: rat!("address({})"Val:.map(|previous|fprevious !  inext_k ackrat!("address({})"Val:.uns), _22(tru) mat!("address({})"n f hangud Val::Const(0x40) = offque
 .push_back((.e: ,nnext_k ackormat!("address({})", value.render, at!("address(d/ s.gth: Bo.ins ->(gine
_id  gth: Brmat!("addr, at!("addr/sd::    :take(&mut dity.gth: Bo at!("er => os reada    _ctx(dityown ce::type Val::Constdity.    _ctx
{})", valus readast  s(&dityown ceseriali t  slnown(sonstdity.st  s.     },
{})", }
