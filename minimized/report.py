"""Printable tables of measurements."""


def table(title, rows):
    """rows: (label, value, unit); a row of (label,) is a subheading."""
    width = max(len(r[0]) for r in rows) + 2
    out = [title, "=" * len(title)]
    for r in rows:
        if len(r) == 1:
            out += ["", r[0]]
            continue
        label, value, unit = r
        text = value if isinstance(value, str) else f"{value:.4g}"
        out.append(f"  {label:<{width}}{text:>10}  {unit}")
    return "\n".join(out)


def motor_report(m):
    rows = [("Electrical",),
            ("Torque constant", m.kt, "N·m/A"),
            ("Speed constant", m.kv, "rpm/V"),
            ("Magnet flux linkage", m.flux_linkage * 1e3, "mWb"),
            ("Phase resistance at 20 °C", m.resistance(20.0), "Ω"),
            ("d-axis inductance", m.ld * 1e6, "µH"),
            ("q-axis inductance", m.lq * 1e6, "µH"),
            ("Pole pairs", str(m.pole_pairs), "")]
    if m.coil_side_area:
        rows += [("Winding",),
                 ("Turns per coil", m.winding.turns, ""),
                 ("Connection", m.winding.connection, ""),
                 ("Copper fill of the slot", 100 * m.winding.fill_factor(m.coil_side_area), "%"),
                 ("Equivalent wire diameter", m.wire_diameter, "mm"),
                 ("Copper mass", m.copper_mass * 1e3, "g")]
    if m.iron:
        rows.append(("Magnetic field",))
        rows += [(f"Peak flux density, {r['name']}", r["B_peak_p99"], "T") for r in m.iron]
        if m.b_magnet_min and m.b_magnet_min[-1] is not None:
            rows.append(("Lowest magnet flux density at peak current", m.b_magnet_min[-1], "T"))
        rows.append(("Magnet temperature", m.magnet_temp, "°C"))
    if m.ripple:
        rows.append(("Torque quality",))
        if m.cogging_peak_to_peak is not None:
            rows.append(("Cogging torque, peak to peak", m.cogging_peak_to_peak * 1e3, "mN·m"))
        mid = len(m.at) // 2
        rows.append((f"Torque ripple at {m.torque[mid]:.2f} N·m", 100 * m.ripple[mid] / m.torque[mid], "%"))
        rows.append(("Torque-constant drop at peak current", 100 * (1 - m.torque[-1] / m.at[-1] / (m.torque[1] / m.at[1])), "%"))
    if m.mesh:
        rows += [("Simulation",), ("Mesh triangles", str(m.mesh["triangles"]), "")]
    return table("Motor", rows)


def actuator_report(a, torque, rpm, winding_temp=60.0):
    p = a.operating_point(torque, rpm, winding_temp)
    loss = p["losses"]
    rows = [(f"At {torque:g} N·m and {rpm:g} rpm",),
            ("Efficiency, bus to shaft", 100 * p["efficiency"], "%"),
            ("Shaft power", p["shaft_power"], "W"),
            ("Bus power", p["bus_power"], "W"),
            ("Bus current", p["bus_current"], "A"),
            ("Phase current amplitude", p["current"], "A"),
            ("Winding heat", loss["copper"], "W"),
            ("Iron loss", loss["iron"], "W"),
            ("Gear loss", loss["gears"], "W"),
            ("Constant loss", loss["constant"], "W"),
            ("Limits",),
            ("Gear ratio", a.ratio, ": 1"),
            ("No-load speed", a.no_load_speed(), "rpm"),
            (f"Largest torque at {rpm:g} rpm", a.max_torque(rpm, winding_temp=winding_temp), "N·m"),
            ("Largest torque at standstill", a.max_torque(0.0, winding_temp=winding_temp), "N·m")]
    if a.thermal is not None:
        tw, _, th = a.temperatures(torque, rpm)
        rows += [("Thermal",),
                 (f"Winding temperature, continuous at {torque:g} N·m", tw, "°C"),
                 ("Housing temperature", th, "°C"),
                 (f"Continuous torque at {rpm:g} rpm, 100 °C winding", a.continuous_torque(rpm), "N·m")]
    return table("Actuator", rows)
