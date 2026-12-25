//! Pure-Rust `Rootcause-Pipe` declarative DSL lexer, parser, AST, and compact agent spec.

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Compact (~420-token) language spec returned by `rootcause spec` and MCP `inspect(detail="spec")`.
pub const ROOTCAUSE_PIPE_SPEC: &str = "\
Rootcause-Pipe v1 (meters, RH Z-up, deterministic u64 seed):
Directives: units(\"m\"); seed(42); target(\"three_js\"|\"godot4\"|\"unity\"|\"unreal5\"); tex_res(512)
Bindings:   name = <constructor> | <stage> | ...
Constructors:
  tree(species, growth=\"annual\", years=60) or
  grow_tree(species, years=60, seed=42, sag=true, record=false, season=\"summer\")
  tree(species, age=0.85, height=14.0, season=\"summer\", stratum=\"tall\", seed=42)
  tree(\"scots_pine\", form=\"hero\"|\"stand\", limbs=69, crown_base=0.46, limb_reach=0.14, limb_pitch_deg=8.0, pipe_exponent=2.04, buckling_safety=1.78): stand = habit fitted to laser-scanned pines
  Discover 100 additional tree species, traits and references with inspect(detail=\"species\").
  understory(species=\"fern\"|\"alpine_shrub\"|\"tussock_grass\", age=0.85, height=0.8, season=\"summer\", seed=42)
  leaf(preset=\"beech\"|\"oak\"|\"maple\"|\"birch\"|\"tropical\", margin=\"serrate\"|\"lobed\"|\"dentate\"|\"crenate\"|\"entire\", seed=42)
  uplift_ridge(size=96, cell_m=8.0, peak_m=260.0, azimuth=28.0, seed=42)
  alpine_massif(preset=\"jagged_peaks\"|\"volcanic_ridge\"|\"emerald_crags\", detail=\"fast\"|\"hero\"|\"cinema\", size=256, tex_res=1024, world_m=960.0, peak_m=380.0, snowline=0.44, seed=42)
  world_tile(tx=0, ty=0, size=65, cell_m=5.0, peak_m=180.0, azimuth=28.0, erode_stages=8, seed=42)
  import_heightmap(path=\"dem.r16\"|\"dem.asc\" | demo=\"matterhorn\"|\"grand_canyon\", size=64, cell_m=5.0, min_z_m=0.0, max_z_m=280.0)
  desert_dunes(preset=\"barchan\"|\"transverse\"|\"linear\"|\"star\", size=64, cell_m=4.0, steps=36, wind_deg=20.0, seed=42)
  rock(preset=\"granite\"|\"sandstone\"|\"limestone\"|\"basalt\"|\"slate\"|\"fjord_overhang\", size_m=4.0, joints=3, moss=0.45, burial=0.24, res=32, seed=42)
  extract_cliffs(terrain=\"alpine\", lithology=\"limestone\", min_slope=36.0, max_cliffs=5, size_m=18.0, joints=3, burial=0.38, moss=0.35)
  ecosystem(terrain=\"alpine\", biome=\"temperate\"|\"alpine_timberline\"|\"tropical\"|\"arid_oasis\", years=60, density=1.0, cliffs=\"cliffs\", roads=\"road\")
  snow_field(terrain=\"alpine\", depth_m=1.4, wind_deg=35.0, whiteout=0.65, overcast_lux=18000.0)
  water_network(terrain=\"alpine\", river_thresh=0.035, lake_height_m=6.0, waterfall_deg=24.0)
  road_network(terrain=\"alpine\", water=\"water\", style=\"gravel\"|\"dirt_trail\"|\"cobble\"|\"asphalt\", width_m=4.5, max_grade_deg=12.0, carve=true)
  neural_clouds(coverage=0.55, sun_elev=26.0, sun_az=130.0)
  biome_world(biome=\"01_tropical_moist\"..\"15_coastal_headland\", desert_sub=\"scrub\"|\"gypsum\"|\"red_outback\"|\"oasis_erg\"|\"sahara_dunes\", weather=\"fair\"|\"cloudy\"|\"overcast\"|\"fog_whiteout\"|\"rain_storm\"|\"winter_snow\", road=true, size=129, tex_res=512, seed=42)
  planet_tile(lat=46.0, lon=7.5, elev_m=850.0, weather=\"fair\", seed=42)
  lidar_csf(demo=true, cloth_m=2.0, rigidity=2, thresh_m=0.45, seed=42)
Stages:
  guide_blueprint(demo=true | front=\"f.svg\", top=\"t.svg\")
  leaves(mode=\"spray_card\"|\"leaf3d\", season=\"summer\"|\"spring\"|\"autumn\"|\"winter\", mean_rgb=(86,104,58))
  auto_rig(beam=\"habel\", preload=\"sag_free\", buckling_margin=4.0, max_joints=128)
  wind(mode=\"pivot_painter_2\"|\"skinned\", mean_mps=6.5, gust_mps=12.0, duration_s=4.0)
  lods(ratios=[1.0, 0.4, 0.15])
  impostor(views=64, cell_px=96, proxy=\"tangram6\"|\"strips8\"|\"quad\"|\"radial_star\"|\"convex_hull\", parallax=true, normal_spread=true, coverage_mips=true)
  erode_analytical(time_myr=0.8, stages=18, erodibility=0.00052)
  soil_creep(years=400.0, k=0.015, sc=1.25)
  detail_zero_drift(amp_m=2.0, wind_deg=35.0)
  stamp_pad(x=0.0, y=0.0, width_m=28.0, length_m=20.0, yaw_deg=18.0, cut_slope=32.0, age_years=120.0)
  ripples_pde(steps=60, amp_m=0.06, wind_deg=20.0)
  geomorph()
  strata(strike=65.0, dip=34.0, bed_m=0.62, undercut=0.58)
  fractures(joints=3) | moss(amount=0.55) | bury(depth=0.30) | material(\"red_sandstone\")
";

/// Embedded GBNF constrained-decoding grammar.
pub const ROOTCAUSE_PIPE_GBNF: &str = include_str!("../../../grammar/rootcause_pipe.gbnf");

#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum ParseError {
    #[error("line {line}:{col}: {message}")]
    Syntax {
        line: usize,
        col: usize,
        message: String,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ArgValue {
    Str(String),
    Num(f64),
    Bool(bool),
    Ident(String),
    Tuple(Vec<ArgValue>),
    List(Vec<ArgValue>),
}

impl ArgValue {
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) | Self::Ident(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_f32(&self) -> Option<f32> {
        match self {
            Self::Num(n) => Some(*n as f32),
            _ => None,
        }
    }

    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Self::Num(n) if *n >= 0.0 => Some(*n as u64),
            _ => None,
        }
    }

    pub fn as_u32(&self) -> Option<u32> {
        match self {
            Self::Num(n) if *n >= 0.0 => Some(*n as u32),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            _ => None,
        }
    }

    pub fn as_rgb_u8(&self) -> Option<[u8; 3]> {
        let items = match self {
            Self::Tuple(v) | Self::List(v) if v.len() == 3 => v,
            _ => return None,
        };
        Some([
            items[0].as_f32()?.round().clamp(0.0, 255.0) as u8,
            items[1].as_f32()?.round().clamp(0.0, 255.0) as u8,
            items[2].as_f32()?.round().clamp(0.0, 255.0) as u8,
        ])
    }

    pub fn as_f32_list(&self) -> Option<Vec<f32>> {
        let items = match self {
            Self::List(v) | Self::Tuple(v) => v,
            _ => return None,
        };
        items.iter().map(|v| v.as_f32()).collect()
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CallArg {
    pub name: Option<String>,
    pub value: ArgValue,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StageCall {
    pub name: String,
    pub args: Vec<CallArg>,
}

impl StageCall {
    pub fn kw(&self, key: &str) -> Option<&ArgValue> {
        self.args
            .iter()
            .find(|a| a.name.as_deref() == Some(key))
            .map(|a| &a.value)
    }

    pub fn pos(&self, idx: usize) -> Option<&ArgValue> {
        self.args
            .iter()
            .filter(|a| a.name.is_none())
            .nth(idx)
            .map(|a| &a.value)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Pipeline {
    pub stages: Vec<StageCall>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum Statement {
    Directive(StageCall),
    Binding { name: String, pipeline: Pipeline },
    Expr(Pipeline),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Program {
    pub statements: Vec<Statement>,
}

#[derive(Debug, Clone, PartialEq)]
enum TokKind {
    Ident(String),
    Str(String),
    Num(f64),
    Eq,
    Pipe,
    LParen,
    RParen,
    LBracket,
    RBracket,
    Comma,
    Semi,
    Newline,
}

#[derive(Debug, Clone)]
struct Tok {
    kind: TokKind,
    line: usize,
    col: usize,
}

fn lex(src: &str) -> Result<Vec<Tok>, ParseError> {
    let mut toks = Vec::new();
    let bytes = src.as_bytes();
    let mut i = 0usize;
    let mut line = 1usize;
    let mut col = 1usize;

    while i < bytes.len() {
        let ch = bytes[i] as char;
        match ch {
            ' ' | '\t' | '\r' => {
                i += 1;
                col += 1;
            }
            '\n' => {
                toks.push(Tok { kind: TokKind::Newline, line, col });
                i += 1;
                line += 1;
                col = 1;
            }
            '/' if i + 1 < bytes.len() && bytes[i + 1] == b'/' => {
                while i < bytes.len() && bytes[i] != b'\n' {
                    i += 1;
                }
            }
            '#' => {
                while i < bytes.len() && bytes[i] != b'\n' {
                    i += 1;
                }
            }
            '=' => {
                toks.push(Tok { kind: TokKind::Eq, line, col });
                i += 1;
                col += 1;
            }
            '|' => {
                toks.push(Tok { kind: TokKind::Pipe, line, col });
                i += 1;
                col += 1;
            }
            '(' => {
                toks.push(Tok { kind: TokKind::LParen, line, col });
                i += 1;
                col += 1;
            }
            ')' => {
                toks.push(Tok { kind: TokKind::RParen, line, col });
                i += 1;
                col += 1;
            }
            '[' => {
                toks.push(Tok { kind: TokKind::LBracket, line, col });
                i += 1;
                col += 1;
            }
            ']' => {
                toks.push(Tok { kind: TokKind::RBracket, line, col });
                i += 1;
                col += 1;
            }
            ',' => {
                toks.push(Tok { kind: TokKind::Comma, line, col });
                i += 1;
                col += 1;
            }
            ';' => {
                toks.push(Tok { kind: TokKind::Semi, line, col });
                i += 1;
                col += 1;
            }
            '"' => {
                let start_col = col;
                i += 1;
                col += 1;
                let mut s = String::new();
                let mut closed = false;
                while i < bytes.len() {
                    let c = bytes[i] as char;
                    if c == '"' {
                        i += 1;
                        col += 1;
                        closed = true;
                        break;
                    }
                    if c == '\\' && i + 1 < bytes.len() {
                        let next = bytes[i + 1] as char;
                        match next {
                            'n' => s.push('\n'),
                            't' => s.push('\t'),
                            '"' => s.push('"'),
                            '\\' => s.push('\\'),
                            other => s.push(other),
                        }
                        i += 2;
                        col += 2;
                        continue;
                    }
                    if c == '\n' {
                        break;
                    }
                    s.push(c);
                    i += 1;
                    col += 1;
                }
                if !closed {
                    return Err(ParseError::Syntax {
                        line,
                        col: start_col,
                        message: "unterminated string literal".to_string(),
                    });
                }
                toks.push(Tok { kind: TokKind::Str(s), line, col: start_col });
            }
            '-' | '0'..='9' => {
                let start_i = i;
                let start_col = col;
                if ch == '-' {
                    i += 1;
                    col += 1;
                }
                let mut seen_dot = false;
                while i < bytes.len() {
                    let c = bytes[i] as char;
                    if c.is_ascii_digit() {
                        i += 1;
                        col += 1;
                    } else if c == '.' && !seen_dot {
                        seen_dot = true;
                        i += 1;
                        col += 1;
                    } else {
                        break;
                    }
                }
                let slice = &src[start_i..i];
                let num = slice.parse::<f64>().map_err(|_| ParseError::Syntax {
                    line,
                    col: start_col,
                    message: format!("invalid number `{slice}`"),
                })?;
                toks.push(Tok { kind: TokKind::Num(num), line, col: start_col });
            }
            c if c.is_ascii_alphabetic() || c == '_' => {
                let start_i = i;
                let start_col = col;
                while i < bytes.len() {
                    let k = bytes[i] as char;
                    if k.is_ascii_alphanumeric() || k == '_' {
                        i += 1;
                        col += 1;
                    } else {
                        break;
                    }
                }
                toks.push(Tok {
                    kind: TokKind::Ident(src[start_i..i].to_string()),
                    line,
                    col: start_col,
                });
            }
            other => {
                return Err(ParseError::Syntax {
                    line,
                    col,
                    message: format!("unexpected character `{other}`"),
                });
            }
        }
    }
    Ok(toks)
}

struct Parser {
    toks: Vec<Tok>,
    pos: usize,
}

impl Parser {
    fn peek(&self) -> Option<&Tok> {
        self.toks.get(self.pos)
    }

    fn peek_non_nl(&self) -> Option<&Tok> {
        let mut idx = self.pos;
        while let Some(t) = self.toks.get(idx) {
            if t.kind != TokKind::Newline {
                return Some(t);
            }
            idx += 1;
        }
        None
    }

    fn skip_seps(&mut self) {
        while let Some(t) = self.peek() {
            if matches!(t.kind, TokKind::Newline | TokKind::Semi) {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn skip_newlines(&mut self) {
        while let Some(t) = self.peek() {
            if t.kind == TokKind::Newline {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn err(&self, msg: impl Into<String>) -> ParseError {
        let (line, col) = self
            .peek()
            .map(|t| (t.line, t.col))
            .unwrap_or((1, 1));
        ParseError::Syntax {
            line,
            col,
            message: msg.into(),
        }
    }

    fn parse_program(&mut self) -> Result<Program, ParseError> {
        let mut statements = Vec::new();
        loop {
            self.skip_seps();
            if self.peek().is_none() {
                break;
            }
            statements.push(self.parse_stmt()?);
        }
        Ok(Program { statements })
    }

    fn parse_stmt(&mut self) -> Result<Statement, ParseError> {
        // Look ahead for `ident = pipeline`
        if let Some(Tok { kind: TokKind::Ident(name), .. }) = self.peek().cloned() {
            if matches!(self.toks.get(self.pos + 1).map(|t| &t.kind), Some(TokKind::Eq)) {
                self.pos += 2;
                self.skip_newlines();
                let pipeline = self.parse_pipeline()?;
                return Ok(Statement::Binding { name, pipeline });
            }
            if matches!(name.as_str(), "units" | "seed" | "target" | "tex_res")
                && matches!(self.toks.get(self.pos + 1).map(|t| &t.kind), Some(TokKind::LParen))
            {
                let call = self.parse_stage_call()?;
                return Ok(Statement::Directive(call));
            }
        }
        let pipeline = self.parse_pipeline()?;
        Ok(Statement::Expr(pipeline))
    }

    fn parse_pipeline(&mut self) -> Result<Pipeline, ParseError> {
        let mut stages = vec![self.parse_stage_call()?];
        while matches!(self.peek_non_nl().map(|t| &t.kind), Some(TokKind::Pipe)) {
            self.skip_newlines();
            self.pos += 1; // consume '|'
            self.skip_newlines();
            stages.push(self.parse_stage_call()?);
        }
        Ok(Pipeline { stages })
    }

    fn parse_stage_call(&mut self) -> Result<StageCall, ParseError> {
        let name = match self.peek().cloned() {
            Some(Tok { kind: TokKind::Ident(id), .. }) => {
                self.pos += 1;
                id
            }
            _ => return Err(self.err("expected stage identifier")),
        };
        if !matches!(self.peek().map(|t| &t.kind), Some(TokKind::LParen)) {
            return Err(self.err(format!("expected `(` after `{name}`")));
        }
        self.pos += 1; // consume '('
        let mut args = Vec::new();
        self.skip_newlines();
        while !matches!(self.peek().map(|t| &t.kind), Some(TokKind::RParen) | None) {
            let arg = if let Some(Tok { kind: TokKind::Ident(k), .. }) = self.peek().cloned() {
                if matches!(self.toks.get(self.pos + 1).map(|t| &t.kind), Some(TokKind::Eq)) {
                    self.pos += 2;
                    let value = self.parse_value()?;
                    CallArg { name: Some(k), value }
                } else {
                    let value = self.parse_value()?;
                    CallArg { name: None, value }
                }
            } else {
                let value = self.parse_value()?;
                CallArg { name: None, value }
            };
            args.push(arg);
            self.skip_newlines();
            if matches!(self.peek().map(|t| &t.kind), Some(TokKind::Comma)) {
                self.pos += 1;
                self.skip_newlines();
            } else {
                break;
            }
        }
        if !matches!(self.peek().map(|t| &t.kind), Some(TokKind::RParen)) {
            return Err(self.err(format!("expected `)` closing `{name}(...)`")));
        }
        self.pos += 1;
        Ok(StageCall { name, args })
    }

    fn parse_value(&mut self) -> Result<ArgValue, ParseError> {
        self.skip_newlines();
        let tok = self.peek().cloned().ok_or_else(|| self.err("unexpected end of input"))?;
        match tok.kind {
            TokKind::Str(s) => {
                self.pos += 1;
                Ok(ArgValue::Str(s))
            }
            TokKind::Num(n) => {
                self.pos += 1;
                Ok(ArgValue::Num(n))
            }
            TokKind::Ident(id) => {
                self.pos += 1;
                match id.as_str() {
                    "true" => Ok(ArgValue::Bool(true)),
                    "false" => Ok(ArgValue::Bool(false)),
                    _ => Ok(ArgValue::Ident(id)),
                }
            }
            TokKind::LParen => {
                self.pos += 1;
                let mut items = Vec::new();
                self.skip_newlines();
                while !matches!(self.peek().map(|t| &t.kind), Some(TokKind::RParen) | None) {
                    items.push(self.parse_value()?);
                    self.skip_newlines();
                    if matches!(self.peek().map(|t| &t.kind), Some(TokKind::Comma)) {
                        self.pos += 1;
                        self.skip_newlines();
                    } else {
                        break;
                    }
                }
                if !matches!(self.peek().map(|t| &t.kind), Some(TokKind::RParen)) {
                    return Err(self.err("expected `)` closing tuple"));
                }
                self.pos += 1;
                Ok(ArgValue::Tuple(items))
            }
            TokKind::LBracket => {
                self.pos += 1;
                let mut items = Vec::new();
                self.skip_newlines();
                while !matches!(self.peek().map(|t| &t.kind), Some(TokKind::RBracket) | None) {
                    items.push(self.parse_value()?);
                    self.skip_newlines();
                    if matches!(self.peek().map(|t| &t.kind), Some(TokKind::Comma)) {
                        self.pos += 1;
                        self.skip_newlines();
                    } else {
                        break;
                    }
                }
                if !matches!(self.peek().map(|t| &t.kind), Some(TokKind::RBracket)) {
                    return Err(self.err("expected `]` closing list"));
                }
                self.pos += 1;
                Ok(ArgValue::List(items))
            }
            _ => Err(self.err("expected value literal")),
        }
    }
}

/// Parse a `Rootcause-Pipe` program into an AST.
pub fn parse_pipe(src: &str) -> Result<Program, ParseError> {
    let toks = lex(src)?;
    let mut parser = Parser { toks, pos: 0 };
    parser.parse_program()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_canonical_architecture_pipe_script() {
        let script = r#"
units("m"); seed(42)

// Milestone 1: Flora
pine = tree("scots_pine", age=0.85, height=14.0)
  | guide_blueprint(demo=true)
  | leaves(mode="spray_card", mean_rgb=(86, 104, 58), season="summer")
  | auto_rig(beam="habel", preload="sag_free", buckling_margin=4.0)
  | wind(mode="pivot_painter_2", gust_mps=12.0)
  | lods(ratios=[1.0, 0.4, 0.15])
  | impostor(views=64, proxy="strips8", parallax=true, normal_spread=true, coverage_mips=true)
"#;
        let prog = parse_pipe(script).expect("canonical pipe script must parse");
        assert_eq!(prog.statements.len(), 3);
        match &prog.statements[2] {
            Statement::Binding { name, pipeline } => {
                assert_eq!(name, "pine");
                assert_eq!(pipeline.stages.len(), 7);
                assert_eq!(pipeline.stages[0].name, "tree");
                assert_eq!(pipeline.stages[2].kw("mean_rgb").unwrap().as_rgb_u8(), Some([86, 104, 58]));
                assert_eq!(pipeline.stages[5].kw("ratios").unwrap().as_f32_list(), Some(vec![1.0, 0.4, 0.15]));
                assert_eq!(pipeline.stages[6].kw("proxy").unwrap().as_str(), Some("strips8"));
            }
            other => panic!("expected binding, got {other:?}"),
        }
        assert!(ROOTCAUSE_PIPE_GBNF.contains("guide_blueprint"));
    }
}
