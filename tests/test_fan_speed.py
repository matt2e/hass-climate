"""Tests for fan speed calculation."""

from __future__ import annotations

from datetime import datetime, timedelta

import pytest
from homeassistant.components.climate import HVACAction, HVACMode
from homeassistant.const import STATE_OFF, STATE_ON

from custom_components.matt_thermostat.climate import (
    FAN_BOOST_BEDTIME_GAP_OFF,
    FAN_BOOST_BEDTIME_GAP_ON,
    FAN_BOOST_GAP_OFF,
    FAN_BOOST_GAP_ON,
    FAN_BOOST_MIN_DWELL,
    SECONDARY_TEMP_OFFSET,
    RoomMode,
    RoomState,
)
from custom_components.matt_thermostat.const import DEFAULT_TOLERANCE

from .conftest import make_hass, make_parent, make_rooms, setup_feedback_switches


class TestCalculateFanSpeed:
    def test_no_unsatisfied_rooms_returns_none(self):
        parent = make_parent(hvac_mode=HVACMode.COOL)
        # All rooms disabled by default (RoomState starts with mode=DISABLED)
        assert parent.calculate_fan_speed() is None

    def test_unsatisfied_primary_room_auto(self):
        """One primary room with 2 vents at 100% in cooling = 2 * 0.5 = 1.0 → auto."""
        parent = make_parent(hvac_mode=HVACMode.COOL)
        rooms = parent._rooms
        # Living Room: primary, 2 vents
        parent._room_states[rooms[0].name] = RoomState(
            mode=RoomMode.PRIMARY, cover_pos=100, is_satisfied=False
        )
        assert parent.calculate_fan_speed() == "auto"

    def test_unsatisfied_primary_rooms_medium_cooling(self):
        """Two primary rooms with enough vents for medium in cooling mode.

        Living Room: 2 vents at 100%, Office: 2 vents at 100%
        Bedroom: secondary 1 vent at 100%
        Total = 5 vents * 0.5 scale = 2.5 → still auto
        Need 6 vents for medium (6 * 0.5 = 3.0).
        """
        parent = make_parent(hvac_mode=HVACMode.COOL)
        rooms = parent._rooms
        parent._room_states[rooms[0].name] = RoomState(
            mode=RoomMode.PRIMARY, cover_pos=100, is_satisfied=False
        )
        parent._room_states[rooms[1].name] = RoomState(
            mode=RoomMode.SECONDARY, cover_pos=100, is_satisfied=True
        )
        parent._room_states[rooms[2].name] = RoomState(
            mode=RoomMode.PRIMARY, cover_pos=100, is_satisfied=False
        )
        # 5 vents * 0.5 = 2.5 → auto
        assert parent.calculate_fan_speed() == "auto"

    def test_medium_fan_heating(self):
        """In heating mode, scale is 1.0. 3 vents at 100% → medium."""
        parent = make_parent(hvac_mode=HVACMode.HEAT)
        rooms = parent._rooms
        parent._room_states[rooms[0].name] = RoomState(
            mode=RoomMode.PRIMARY, cover_pos=100, is_satisfied=False
        )
        parent._room_states[rooms[1].name] = RoomState(
            mode=RoomMode.SECONDARY, cover_pos=100, is_satisfied=True
        )
        # Living room 2 vents + bedroom 1 vent = 3 vents * 1.0 = 3.0 → medium
        assert parent.calculate_fan_speed() == "medium"

    def test_high_fan_heating(self):
        """5+ vents at 1.0 scale → high."""
        parent = make_parent(hvac_mode=HVACMode.HEAT)
        rooms = parent._rooms
        # All rooms primary, all open
        for room in rooms:
            parent._room_states[room.name] = RoomState(
                mode=RoomMode.PRIMARY, cover_pos=100, is_satisfied=False
            )
        # 2 + 1 + 2 = 5 vents * 1.0 = 5.0 → high
        assert parent.calculate_fan_speed() == "high"

    def test_half_open_vents(self):
        """Partially open covers contribute proportionally."""
        parent = make_parent(hvac_mode=HVACMode.HEAT)
        rooms = parent._rooms
        # All rooms primary but at 50%
        for room in rooms:
            parent._room_states[room.name] = RoomState(
                mode=RoomMode.PRIMARY, cover_pos=50, is_satisfied=False
            )
        # (2*0.5 + 1*0.5 + 2*0.5) * 1.0 = 2.5 → auto
        assert parent.calculate_fan_speed() == "auto"

    def test_disabled_rooms_not_counted(self):
        parent = make_parent(hvac_mode=HVACMode.HEAT)
        rooms = parent._rooms
        parent._room_states[rooms[0].name] = RoomState(
            mode=RoomMode.DISABLED, cover_pos=100, is_satisfied=False
        )
        assert parent.calculate_fan_speed() is None

    def test_satisfied_primary_rooms_dont_turn_on(self):
        """Even with vents open, if all primary rooms are satisfied, fan is off."""
        parent = make_parent(hvac_mode=HVACMode.COOL)
        rooms = parent._rooms
        parent._room_states[rooms[0].name] = RoomState(
            mode=RoomMode.PRIMARY, cover_pos=100, is_satisfied=True
        )
        assert parent.calculate_fan_speed() is None

    def test_custom_room_unsatisfied_turns_on(self):
        parent = make_parent(hvac_mode=HVACMode.COOL)
        rooms = parent._rooms
        parent._room_states[rooms[0].name] = RoomState(
            mode=RoomMode.CUSTOM, cover_pos=100, is_satisfied=False
        )
        assert parent.calculate_fan_speed() == "auto"

    def test_secondary_unsatisfied_does_not_turn_on(self):
        """Secondary rooms cannot trigger the AC by themselves."""
        parent = make_parent(hvac_mode=HVACMode.COOL)
        rooms = parent._rooms
        parent._room_states[rooms[1].name] = RoomState(
            mode=RoomMode.SECONDARY, cover_pos=100, is_satisfied=False
        )
        assert parent.calculate_fan_speed() is None

    def test_fan_only_uses_cooling_scale(self):
        """FAN_ONLY mode uses default scale (1.0), not the cooling 0.5 scale."""
        parent = make_parent(hvac_mode=HVACMode.FAN_ONLY)
        rooms = parent._rooms
        parent._room_states[rooms[0].name] = RoomState(
            mode=RoomMode.PRIMARY, cover_pos=100, is_satisfied=False
        )
        parent._room_states[rooms[1].name] = RoomState(
            mode=RoomMode.SECONDARY, cover_pos=100, is_satisfied=True
        )
        # 2 + 1 = 3 vents * 1.0 = 3.0 → medium
        assert parent.calculate_fan_speed() == "medium"


def _boost_parent(hvac_mode: HVACMode = HVACMode.COOL, hass=None):
    """Living Room + Office primary, unsatisfied, fully open: 4 vents.

    4 raw vents is exactly FAN_BOOST_MIN_VENTS, and the base speed is "auto"
    in COOL (4 * 0.5 = 2.0) and "medium" in HEAT (4 * 1.0 = 4.0), so any
    "high" seen here comes from the boost.
    """
    parent = make_parent(hass, hvac_mode=hvac_mode)
    rooms = parent._rooms
    for room in (rooms[0], rooms[2]):
        parent._room_states[room.name] = RoomState(
            mode=RoomMode.PRIMARY, cover_pos=100, is_satisfied=False
        )
    return parent


def _age_boost_dwell(parent) -> None:
    """Pretend the last boost state change happened over a dwell ago."""
    parent._fan_boost_changed_at = (
        datetime.now() - FAN_BOOST_MIN_DWELL - timedelta(seconds=1)
    )


def _fan_modes(hass) -> list[str]:
    return [
        c[0][2]["fan_mode"]
        for c in hass.services.async_call.call_args_list
        if c[0][:2] == ("climate", "set_fan_mode")
    ]


# A gap comfortably past the daytime on threshold.
BIG_GAP = FAN_BOOST_GAP_ON + 0.5
# A gap comfortably inside the daytime off threshold.
SMALL_GAP = FAN_BOOST_GAP_OFF - 0.6


class TestFanBoost:
    @pytest.mark.parametrize("gap_on", [FAN_BOOST_GAP_ON, FAN_BOOST_BEDTIME_GAP_ON])
    def test_on_threshold_clears_secondary_band(self, gap_on):
        """A room promoted from secondary starts at most this far behind, so
        promotion alone must not be enough to boost."""
        assert gap_on > SECONDARY_TEMP_OFFSET + DEFAULT_TOLERANCE

    def test_thresholds_have_hysteresis(self):
        assert FAN_BOOST_GAP_OFF < FAN_BOOST_GAP_ON
        assert FAN_BOOST_BEDTIME_GAP_OFF < FAN_BOOST_BEDTIME_GAP_ON

    def test_no_gap_keeps_base_speed(self):
        parent = _boost_parent()
        assert parent.calculate_fan_speed() == "auto"
        assert parent._fan_boost_active is False

    def test_enters_at_threshold_holds_and_exits(self):
        parent = _boost_parent()
        assert parent.calculate_fan_speed(gap=FAN_BOOST_GAP_ON - 0.1) == "auto"
        assert parent.calculate_fan_speed(gap=FAN_BOOST_GAP_ON) == "high"
        assert parent._fan_boost_active is True

        _age_boost_dwell(parent)
        # inside the hysteresis band: stays boosted
        mid = (FAN_BOOST_GAP_ON + FAN_BOOST_GAP_OFF) / 2
        assert parent.calculate_fan_speed(gap=mid) == "high"
        assert parent.calculate_fan_speed(gap=FAN_BOOST_GAP_OFF + 0.1) == "high"
        assert parent.calculate_fan_speed(gap=FAN_BOOST_GAP_OFF) == "auto"
        assert parent._fan_boost_active is False

    def test_bedtime_needs_bigger_gap(self):
        parent = _boost_parent()
        on, off = FAN_BOOST_BEDTIME_GAP_ON, FAN_BOOST_BEDTIME_GAP_OFF
        assert parent.calculate_fan_speed(gap=on - 0.1, bedtime=True) == "auto"
        assert parent.calculate_fan_speed(gap=on, bedtime=True) == "high"

        _age_boost_dwell(parent)
        assert parent.calculate_fan_speed(gap=off + 0.1, bedtime=True) == "high"
        assert parent.calculate_fan_speed(gap=off, bedtime=True) == "auto"

    def test_no_boost_under_min_vents(self):
        """Living Room (2) + Bedroom (1) = 3 vents: never boosted."""
        parent = make_parent(hvac_mode=HVACMode.COOL)
        rooms = parent._rooms
        parent._room_states[rooms[0].name] = RoomState(
            mode=RoomMode.PRIMARY, cover_pos=100, is_satisfied=False
        )
        parent._room_states[rooms[1].name] = RoomState(
            mode=RoomMode.SECONDARY, cover_pos=100, is_satisfied=True
        )
        assert parent.calculate_fan_speed(gap=BIG_GAP) == "auto"
        assert parent._fan_boost_active is False

    def test_vents_closing_ends_boost_within_dwell(self):
        parent = _boost_parent()
        assert parent.calculate_fan_speed(gap=BIG_GAP) == "high"

        # Office satisfied and its vent closed: 2 vents left
        office = parent._rooms[2].name
        parent._room_states[office].cover_pos = 0
        parent._room_states[office].is_satisfied = True
        assert parent.calculate_fan_speed(gap=BIG_GAP) == "auto"
        assert parent._fan_boost_active is False

    def test_dwell_blocks_quick_exit(self):
        parent = _boost_parent()
        assert parent.calculate_fan_speed(gap=BIG_GAP) == "high"
        # gap collapses straight away, but the boost must run a full dwell
        assert parent.calculate_fan_speed(gap=SMALL_GAP) == "high"
        _age_boost_dwell(parent)
        assert parent.calculate_fan_speed(gap=SMALL_GAP) == "auto"

    def test_dwell_blocks_quick_reentry(self):
        parent = _boost_parent()
        assert parent.calculate_fan_speed(gap=BIG_GAP) == "high"
        _age_boost_dwell(parent)
        assert parent.calculate_fan_speed(gap=SMALL_GAP) == "auto"
        # gap jumps back up, but the boost must stay off for a full dwell
        assert parent.calculate_fan_speed(gap=BIG_GAP) == "auto"
        _age_boost_dwell(parent)
        assert parent.calculate_fan_speed(gap=BIG_GAP) == "high"

    def test_heat_boosts_over_base_speed(self):
        parent = _boost_parent(HVACMode.HEAT)
        assert parent.calculate_fan_speed(gap=FAN_BOOST_GAP_ON - 0.1) == "medium"
        assert parent.calculate_fan_speed(gap=FAN_BOOST_GAP_ON) == "high"

    def test_clears_when_ac_turns_off(self):
        parent = _boost_parent()
        assert parent.calculate_fan_speed(gap=BIG_GAP) == "high"
        for state in parent._room_states.values():
            state.is_satisfied = True
        assert parent.calculate_fan_speed(gap=BIG_GAP) is None
        assert parent._fan_boost_active is False
        # cleared, not just switched off: no dwell carried into the next run
        assert parent._fan_boost_changed_at is None


class TestFanBoostGap:
    def test_cool_gap_is_above_target(self):
        parent = make_parent(hvac_mode=HVACMode.COOL)
        assert parent._max_gap(None, 23.5, 22.0) == 1.5
        assert parent._max_gap(1.5, 22.5, 22.0) == 1.5
        assert parent._max_gap(1.5, 24.0, 22.0) == 2.0

    def test_heat_gap_is_below_target(self):
        parent = make_parent(hvac_mode=HVACMode.HEAT)
        assert parent._max_gap(None, 20.5, 22.0) == 1.5
        assert parent._max_gap(None, 23.0, 22.0) == -1.0

    def test_fan_only_never_has_gap(self):
        parent = make_parent(hvac_mode=HVACMode.FAN_ONLY)
        assert parent._max_gap(None, 30.0, 22.0) is None


def _boost_hass(temps: dict[str, float], **kwargs):
    return make_hass(
        room_temps={
            "sensor.living_room_temp": temps.get("living", 22.0),
            "sensor.bedroom_temp": temps.get("bedroom", 22.0),
            "sensor.office_temp": temps.get("office", 22.0),
        },
        cover_positions={
            "cover.living_room_vent": 100,
            "cover.bedroom_vent": 100,
            "cover.office_vent": 100,
        },
        light_states={
            "light.living_room": STATE_ON,
            "light.office": STATE_ON,
        },
        real_climate_action=HVACAction.COOLING,
        real_climate_state=HVACMode.COOL,
        **kwargs,
    )


def _lights_on(parent) -> None:
    for room in parent._rooms:
        if room.light_entity:
            parent._room_states[room.name].light_on = True


class TestFanBoostControlLoop:
    @pytest.mark.asyncio
    async def test_cool_boosts_on_hottest_primary(self):
        hass = _boost_hass({"living": 24.6, "office": 22.5})
        parent = make_parent(hass, target_temp=22.0, hvac_mode=HVACMode.COOL)
        setup_feedback_switches(hass)
        _lights_on(parent)

        await parent._async_control_real_climate()

        assert _fan_modes(hass) == ["high"]
        assert parent._fan_boost_active is True

    @pytest.mark.asyncio
    async def test_cool_small_gap_not_boosted(self):
        hass = _boost_hass({"living": 24.4, "office": 22.5})
        parent = make_parent(hass, target_temp=22.0, hvac_mode=HVACMode.COOL)
        setup_feedback_switches(hass)
        _lights_on(parent)

        await parent._async_control_real_climate()

        assert "high" not in _fan_modes(hass)
        assert parent._fan_boost_active is False

    @pytest.mark.asyncio
    async def test_heat_mirrors_cool(self):
        hass = _boost_hass({"living": 19.4, "office": 21.5})
        parent = make_parent(hass, target_temp=22.0, hvac_mode=HVACMode.HEAT)
        setup_feedback_switches(hass)
        _lights_on(parent)

        await parent._async_control_real_climate()

        assert _fan_modes(hass) == ["high"]

    @pytest.mark.asyncio
    async def test_heat_room_above_target_not_boosted(self):
        hass = _boost_hass({"living": 23.6, "office": 21.5})
        parent = make_parent(hass, target_temp=22.0, hvac_mode=HVACMode.HEAT)
        setup_feedback_switches(hass)
        _lights_on(parent)

        await parent._async_control_real_climate()

        assert "high" not in _fan_modes(hass)

    @pytest.mark.asyncio
    async def test_custom_room_uses_its_own_target(self):
        """Office at 22.6 is fine against 22 but 2.6 behind its own 20."""
        hass = _boost_hass({"living": 22.5, "office": 22.6})
        parent = make_parent(hass, target_temp=22.0, hvac_mode=HVACMode.COOL)
        setup_feedback_switches(hass)
        _lights_on(parent)
        office = parent._child_thermostats["Office"]
        office._hvac_mode = HVACMode.COOL
        office._target_temp = 20.0

        await parent._async_control_real_climate()

        assert parent._room_states["Office"].mode == RoomMode.CUSTOM
        assert _fan_modes(hass) == ["high"]

    @pytest.mark.asyncio
    async def test_bedtime_uses_bedtime_thresholds(self):
        """Bedtime makes Bedroom the only primary; give it 4 vents so the
        vent floor is met and only the gap threshold decides."""
        rooms = make_rooms()
        rooms[1].vents = 4
        hass = _boost_hass({"bedroom": 24.8, "living": 23.0}, bedtime=STATE_ON)
        parent = make_parent(
            hass, rooms=rooms, target_temp=22.0, hvac_mode=HVACMode.COOL
        )
        setup_feedback_switches(hass)

        # 2.8 behind: enough by day, not at bedtime
        await parent._async_control_real_climate()
        assert "high" not in _fan_modes(hass)
        assert parent._fan_boost_active is False

    @pytest.mark.asyncio
    async def test_bedtime_boosts_when_far_behind(self):
        rooms = make_rooms()
        rooms[1].vents = 4
        hass = _boost_hass({"bedroom": 25.1, "living": 23.0}, bedtime=STATE_ON)
        parent = make_parent(
            hass, rooms=rooms, target_temp=22.0, hvac_mode=HVACMode.COOL
        )
        setup_feedback_switches(hass)

        await parent._async_control_real_climate()
        assert _fan_modes(hass) == ["high"]

    @pytest.mark.asyncio
    async def test_status_text_marks_boost(self):
        hass = _boost_hass({"living": 24.6, "office": 22.5})
        parent = make_parent(hass, target_temp=22.0, hvac_mode=HVACMode.COOL)
        setup_feedback_switches(hass)
        _lights_on(parent)

        await parent._async_control_real_climate()

        outputs = [
            c[0][2]["value"]
            for c in hass.services.async_call.call_args_list
            if c[0][:2] == ("input_text", "set_value")
        ]
        assert outputs[-1].startswith("⇈ ")

    @pytest.mark.asyncio
    async def test_clears_in_manual_mode(self):
        hass = _boost_hass({"living": 23.6}, manual=STATE_ON)
        parent = _boost_parent(hass=hass)
        parent._fan_boost_active = True
        parent._fan_boost_changed_at = datetime.now()

        await parent._async_control_real_climate()

        assert parent._fan_boost_active is False
        assert parent._fan_boost_changed_at is None

    @pytest.mark.asyncio
    async def test_clears_when_away(self):
        hass = _boost_hass({"living": 23.6}, presence=STATE_OFF)
        parent = _boost_parent(hass=hass)
        setup_feedback_switches(hass)
        parent._fan_boost_active = True
        parent._fan_boost_changed_at = datetime.now()

        await parent._async_control_real_climate()

        assert parent._fan_boost_active is False
        assert parent._fan_boost_changed_at is None
        assert "high" not in _fan_modes(hass)

    @pytest.mark.asyncio
    async def test_clears_when_parent_off(self):
        hass = _boost_hass({"living": 23.6})
        parent = _boost_parent(HVACMode.OFF, hass=hass)
        setup_feedback_switches(hass)
        parent._fan_boost_active = True
        parent._fan_boost_changed_at = datetime.now()

        await parent._async_control_real_climate()

        assert parent._fan_boost_active is False
        assert "high" not in _fan_modes(hass)

    @pytest.mark.asyncio
    async def test_clears_on_hvac_mode_change(self):
        hass = _boost_hass({"living": 22.0})
        parent = _boost_parent(hass=hass)
        setup_feedback_switches(hass)
        parent._fan_boost_active = True
        parent._fan_boost_changed_at = datetime.now()

        await parent.async_set_hvac_mode(HVACMode.HEAT)

        assert parent._fan_boost_active is False


def _living_in_grace(parent, minutes: float) -> None:
    """Living Room's sensor has been unavailable for ``minutes``."""
    parent._room_states["Living Room"].sensor_unavailable_since = (
        datetime.now() - timedelta(minutes=minutes)
    )


class TestFanBoostSensorGrace:
    """A demand room's sensor briefly out must not read as 'caught up'."""

    def test_hold_keeps_boost_after_dwell(self):
        parent = _boost_parent()
        assert parent.calculate_fan_speed(gap=BIG_GAP) == "high"
        _age_boost_dwell(parent)
        assert parent.calculate_fan_speed(gap=None, hold_boost=True) == "high"
        assert parent.calculate_fan_speed(gap=SMALL_GAP, hold_boost=True) == "high"
        assert parent.calculate_fan_speed(gap=None) == "auto"

    def test_hold_does_not_start_boost(self):
        parent = _boost_parent()
        assert parent.calculate_fan_speed(gap=BIG_GAP, hold_boost=True) == "auto"
        assert parent._fan_boost_active is False

    def test_hold_still_honours_vent_floor(self):
        parent = _boost_parent()
        assert parent.calculate_fan_speed(gap=BIG_GAP) == "high"
        office = parent._rooms[2].name
        parent._room_states[office].cover_pos = 0
        parent._room_states[office].is_satisfied = True
        assert parent.calculate_fan_speed(gap=None, hold_boost=True) == "auto"

    @pytest.mark.asyncio
    async def test_boost_held_while_hot_room_in_grace(self):
        hass = _boost_hass(
            {"office": 22.5}, unavailable_sensors=["sensor.living_room_temp"]
        )
        parent = _boost_parent(hass=hass)
        setup_feedback_switches(hass)
        _lights_on(parent)
        _living_in_grace(parent, 2)
        parent._fan_boost_active = True
        _age_boost_dwell(parent)

        await parent._async_control_real_climate()

        assert parent._room_states["Living Room"].is_satisfied is False
        assert parent._fan_boost_active is True
        assert _fan_modes(hass) == ["high"]

    @pytest.mark.asyncio
    async def test_boost_ends_once_room_neutralized(self):
        hass = _boost_hass(
            {"office": 22.5}, unavailable_sensors=["sensor.living_room_temp"]
        )
        parent = _boost_parent(hass=hass)
        setup_feedback_switches(hass)
        _lights_on(parent)
        _living_in_grace(parent, 6)
        parent._fan_boost_active = True
        _age_boost_dwell(parent)

        await parent._async_control_real_climate()

        assert parent._room_states["Living Room"].is_satisfied is True
        assert parent._fan_boost_active is False
        assert "high" not in _fan_modes(hass)

    @pytest.mark.asyncio
    async def test_no_new_boost_while_room_in_grace(self):
        hass = _boost_hass(
            {"office": 25.0}, unavailable_sensors=["sensor.living_room_temp"]
        )
        parent = _boost_parent(hass=hass)
        setup_feedback_switches(hass)
        _lights_on(parent)
        _living_in_grace(parent, 2)

        await parent._async_control_real_climate()

        assert parent._fan_boost_active is False
        assert "high" not in _fan_modes(hass)
