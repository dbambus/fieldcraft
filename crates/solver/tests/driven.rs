//! Driven steps against theory (docs/rfc/0001-phase3-driven.md): straight rectangular guides
//! built in code, two TE₁₀ ports, solved by `solve_driven` and compared with Pozar's closed forms
//! (D. M. Pozar, *Microwave Engineering*, 4th ed., Wiley 2012, §3.3 and ch. 2).

mod common;

use std::collections::BTreeMap;
use std::f64::consts::PI;

use common::*;
use fieldcraft_model::*;
use fieldcraft_solver::cavity::{SPEED_OF_LIGHT, VACUUM_PERMEABILITY};
use fieldcraft_solver::{DrivenResult, Limits, solve_driven};
use num_complex::Complex64;

/// The guide: broad side a along x, narrow side b along y, length along z (metres).
const SIDES: [f64; 3] = [1.0, 0.5, 2.0];

/// 1.5 times TE₁₀'s cutoff c₀ / (2a).
const F: f64 = 1.5 * SPEED_OF_LIGHT / 2.0;

/// A guide of `cells` per axis, the material of each element by its centroid ((εᵣ, μᵣ)), ports 1
/// and 2 on its ends z = 0 and z = L, `walls` on its four sides, a driven step of `order` from
/// `start` to `stop` Hz in `points`.
fn guide(
    cells: [usize; 3],
    order: u8,
    material: impl Fn([f64; 3]) -> (f64, f64),
    walls: BoundaryCondition,
    (start, stop, points): (f64, f64, u32),
) -> Grid {
    let mut g = grid(cells, ElementKind::Tet4, |p| [0, 1, 2].map(|k| SIDES[k] * p[k]));
    sections(&mut g, material);
    g.model.add_step(Step::new("Step", Procedure::Driven { start_hz: start, stop_hz: stop, points, order }), None).unwrap();
    let sides: Vec<ElementFace> = (0..2).flat_map(|a| [0.0, 1.0].map(|s| (a, s))).flat_map(|(a, s)| g.faces_where(|p| p[a] == s)).collect();
    g.model.add_set("walls", Set { faces: sides, ..Set::default() }).unwrap();
    g.bc("walls", walls);
    for (port, end) in [(1, 0.0), (2, 1.0)] {
        let name = format!("port{port}");
        let faces = g.faces_where(|p| p[2] == end);
        g.model.add_set(&name, Set { faces, ..Set::default() }).unwrap();
        g.bc(&name, BoundaryCondition::WaveguidePort { target: Target::Set(name.clone()), port });
    }
    g
}

/// A section per material ((εᵣ, μᵣ) by element centroid).
fn sections(g: &mut Grid, material: impl Fn([f64; 3]) -> (f64, f64)) {
    let mut regions: BTreeMap<(u64, u64), Vec<u32>> = BTreeMap::new();
    for (label, e) in g.model.elements() {
        let c = e.nodes.iter().fold([0.0; 3], |a, n| {
            let p = g.model.nodes()[n].xyz;
            [0, 1, 2].map(|k| a[k] + p[k] / 4.0)
        });
        let (eps, mu) = material(c);
        regions.entry((eps.to_bits(), mu.to_bits())).or_default().push(*label);
    }
    for (i, ((eps, mu), elements)) in regions.into_iter().enumerate() {
        let (set, name) = (format!("region{i}"), format!("medium{i}"));
        let em = Electromagnetic { permittivity: f64::from_bits(eps), permeability: f64::from_bits(mu) };
        g.model.add_set(&set, Set { elements, ..Set::default() }).unwrap();
        g.model.add_material(&name, Material { electromagnetic: Some(em), ..Material::default() }).unwrap();
        g.model.add_section(&name, Section { set, material: name.clone(), kind: SectionKind::Solid {}, formulation: full() }).unwrap();
    }
}

fn vacuum(_: [f64; 3]) -> (f64, f64) {
    (1.0, 1.0)
}

fn pec() -> BoundaryCondition {
    BoundaryCondition::PerfectConductor { target: Target::Set("walls".into()) }
}

fn solve(g: &Grid) -> DrivenResult {
    solve_driven(&g.model, None, &Limits::default()).unwrap()
}

fn s(r: &DrivenResult, point: usize, q: usize, p: usize) -> Complex64 {
    let [re, im] = r.points[point].s[q][p];
    Complex64::new(re, im)
}

/// TE₁₀'s β in a guide filled with εᵣ (Pozar eq. 3.84).
fn beta(f: f64, eps: f64) -> f64 {
    let k = 2.0 * PI * f / SPEED_OF_LIGHT;
    (k * k * eps - (PI / SIDES[0]).powi(2)).sqrt()
}

#[test]
fn a_matched_guide_passes_its_mode_with_the_phase_of_its_length() {
    let r = solve(&guide([3, 1, 6], 2, vacuum, pec(), (F, F, 1)));
    assert_eq!(r.ports.len(), 2);
    assert!(r.warnings.is_empty(), "{:?}", r.warnings);
    let (s11, s21, s12) = (s(&r, 0, 0, 0), s(&r, 0, 1, 0), s(&r, 0, 0, 1));
    // No walls lose power: |S11|² + |S21|² = 1 to rounding.
    assert!((s11.norm_sqr() + s21.norm_sqr() - 1.0).abs() < 1e-9, "{s11} {s21}");
    // Reciprocal, as a complex symmetric system is: S12 = S21.
    assert!((s12 - s21).norm() < 1e-9, "{s12} against {s21}");
    // Matched: nothing reflects but the mesh's dispersion; S21 = e^{−jβL} (Pozar §3.3). On
    // 3 × 1 × 6 cells at order 2: |S11| 9e-4, βL 0.04 % high.
    assert!(s11.norm() < 0.005, "|S11| {}", s11.norm());
    let exact = beta(F, 1.0) * SIDES[2];
    let wrapped = (-s21.arg()).rem_euclid(2.0 * PI);
    let phase = wrapped + 2.0 * PI * ((exact - wrapped) / (2.0 * PI)).round();
    assert!((phase / exact - 1.0).abs() < 0.002, "βL {phase} against {exact}");
    // β is the closed form's.
    assert!((r.points[0].beta[0][0] / beta(F, 1.0) - 1.0).abs() < 1e-12);
    assert!((r.ports[0].cutoff / (SPEED_OF_LIGHT / 2.0) - 1.0).abs() < 1e-12);
}

#[test]
fn lossy_walls_absorb_what_pozars_attenuation_gives() {
    // A poor metal, so the loss is well above the mesh's reflection: σ = 1000 S/m, skin depth
    // 3.4 cm against a 1 m guide (a good conductor still). α_c of TE₁₀ (Pozar eq. 3.96).
    let sigma = 1000.0;
    let walls = BoundaryCondition::Conductor { target: Target::Set("walls".into()), conductivity: sigma, permeability: 1.0 };
    let r = solve(&guide([3, 1, 6], 2, vacuum, walls, (F, F, 1)));
    let (s11, s21) = (s(&r, 0, 0, 0), s(&r, 0, 1, 0));
    let absorbed = 1.0 - s11.norm_sqr() - s21.norm_sqr();
    let [a, b, l] = SIDES;
    let omega = 2.0 * PI * F;
    let k = omega / SPEED_OF_LIGHT;
    let eta = VACUUM_PERMEABILITY * SPEED_OF_LIGHT;
    let rs = (omega * VACUUM_PERMEABILITY / (2.0 * sigma)).sqrt();
    let alpha = rs / (a.powi(3) * b * beta(F, 1.0) * k * eta) * (2.0 * b * PI * PI + a.powi(3) * k * k);
    let exact = 1.0 - (-2.0 * alpha * l).exp();
    // 3.90 % against 3.80 % on 3 × 1 × 6 cells at order 2.
    assert!((absorbed / exact - 1.0).abs() < 0.05, "absorbed {absorbed} against {exact}");
}

#[test]
fn a_dielectric_slab_reflects_as_its_line_section() {
    // εᵣ = 2.25 over the middle third of the guide: a line section of Z₂ = ωμ₀/β₂ and length d
    // between lines of Z₁ (Pozar ch. 2, eq. 2.44 for its input impedance).
    let eps = 2.25;
    let (z1, z2) = (SIDES[2] / 3.0, 2.0 * SIDES[2] / 3.0);
    let r = solve(&guide([3, 1, 12], 2, |c| if c[2] > z1 && c[2] < z2 { (eps, 1.0) } else { (1.0, 1.0) }, pec(), (F, F, 1)));
    let (b1, b2) = (beta(F, 1.0), beta(F, eps));
    let omega = 2.0 * PI * F;
    let (zl1, zl2) = (omega * VACUUM_PERMEABILITY / b1, omega * VACUUM_PERMEABILITY / b2);
    let t = Complex64::new(0.0, (b2 * (z2 - z1)).tan());
    let zin = zl2 * (zl1 + zl2 * t) / (zl2 + zl1 * t);
    let gamma = (zin - zl1) / (zin + zl1);
    let (s11, s21) = (s(&r, 0, 0, 0), s(&r, 0, 1, 0));
    assert!((s11.norm() - gamma.norm()).abs() < 0.01, "|S11| {} against {}", s11.norm(), gamma.norm());
    assert!((s21.norm() - (1.0 - gamma.norm_sqr()).sqrt()).abs() < 0.01, "|S21| {}", s21.norm());
}

#[test]
fn below_cutoff_the_mode_is_reflected_and_the_step_warns() {
    let r = solve(&guide([3, 1, 6], 1, vacuum, pec(), (0.5 * F, 0.5 * F, 1)));
    assert!(r.warnings.iter().any(|w| w.contains("below cutoff")), "{:?}", r.warnings);
    assert!(r.points[0].beta[0][1] < 0.0 && r.points[0].beta[0][0] == 0.0);
    // The field decays as e^{−αL}, α = √(k_c² − k₀²): what gets through is of that order (the
    // coarse first-order mesh within a factor of two).
    let k = PI * F / SPEED_OF_LIGHT;
    let decay = (-((PI / SIDES[0]).powi(2) - k * k).sqrt() * SIDES[2]).exp();
    let through = s(&r, 0, 1, 0).norm();
    assert!(through > 0.5 * decay && through < 2.0 * decay, "|S21| {through} against e^(−αL) {decay}");
}

#[test]
fn a_sweep_gives_a_point_per_frequency() {
    let r = solve(&guide([3, 1, 6], 1, vacuum, pec(), (F, 1.2 * F, 3)));
    let f: Vec<f64> = r.points.iter().map(|p| p.frequency).collect();
    assert_eq!(f.len(), 3);
    assert!((f[1] - 1.1 * F).abs() < 1e-6 * F && f[2] == 1.2 * F, "{f:?}");
}

#[test]
fn ports_that_do_not_fit_are_refused() {
    // The same number twice.
    let mut g = guide([2, 1, 2], 1, vacuum, pec(), (F, F, 1));
    g.model.replace_boundary_condition("port2", BoundaryCondition::WaveguidePort { target: Target::Set("port2".into()), port: 1 }).unwrap();
    assert!(solve_driven(&g.model, None, &Limits::default()).unwrap_err().to_string().contains("twice"));
    // Half a cross-section: not the rectangle of its own extent? It is (a smaller rectangle);
    // a port on two faces of different planes is not one plane.
    let mut g = guide([2, 1, 2], 1, vacuum, pec(), (F, F, 1));
    let mut faces = g.faces_where(|p| p[2] == 0.0);
    faces.extend(g.faces_where(|p| p[0] == 1.0));
    g.model.replace_set("port1", Set { faces, ..Set::default() }).unwrap();
    assert!(solve_driven(&g.model, None, &Limits::default()).is_err());
    // No port at all.
    let mut g = guide([2, 1, 2], 1, vacuum, pec(), (F, F, 1));
    for name in ["port1", "port2"] {
        g.model.set_boundary_condition_active("Step", name, false).unwrap();
    }
    let refused = solve_driven(&g.model, None, &Limits::default()).unwrap_err().to_string();
    assert!(refused.contains("waveguide port"), "{refused}");
}
