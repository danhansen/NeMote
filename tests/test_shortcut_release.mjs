import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import test from 'node:test';

const source = readFileSync(new URL(
    '../extensions/gnome-shell/nemote@dhansen.dev/shortcutRelease.js', import.meta.url), 'utf8');
const {commonModifierMask, ShortcutReleaseGuard} =
    await import(`data:text/javascript;base64,${Buffer.from(source).toString('base64')}`);
const masks = {super: 64, control: 4, shift: 1};

test('only modifiers required by all configured alternatives are watched', () => {
    assert.equal(commonModifierMask(['<Super>d'], masks), 64);
    assert.equal(commonModifierMask(['<Super><Control>d'], masks), 68);
    assert.equal(commonModifierMask(['<Super>d', '<Super>f'], masks), 64);
    assert.equal(commonModifierMask(['<Super>d', '<Control>d'], masks), 0);
    for (const values of [[], ['F8'], ['<Hyper>d'], ['<Super>d', 'F8']])
        assert.equal(commonModifierMask(values, masks), 0);
});

function fixture(modifiers = 64, mask = 64) {
    const released = [];
    const timers = new Map();
    let serial = 0;
    const guard = new ShortcutReleaseGuard({
        readModifiers: () => modifiers,
        readMask: () => mask,
        schedule: cb => { timers.set(++serial, cb); return serial; },
        cancel: id => timers.delete(id),
        release: id => released.push(id),
    });
    return {guard, released, timers, setModifiers: value => { modifiers = value; },
        tick: () => {
            for (const [id, cb] of timers)
                if (!cb()) timers.delete(id);
        }};
}

test('modifier-first release stops once, without key-repeat or a portal release', () => {
    const f = fixture();
    f.guard.update(1);
    f.tick();
    assert.deepEqual(f.released, []);
    f.setModifiers(0);
    f.tick();
    f.guard.update(1); // Repeated metrics/state must not rearm the same hold.
    assert.deepEqual(f.released, [1]);
    assert.equal(f.timers.size, 0);
});

test('normal portal release cancels the fallback; unrelated modifier changes do not stop', () => {
    const f = fixture(65);
    f.guard.update(1);
    f.setModifiers(64); // Shift was unrelated to Super+D.
    f.tick();
    f.guard.update(0); // D-first release delivered normally by the portal.
    f.setModifiers(0);
    f.tick();
    assert.deepEqual(f.released, []);
    assert.equal(f.timers.size, 0);
});

test('fast releases, multi-modifier chords, teardown and new holds', () => {
    const fast = fixture(0);
    fast.guard.update(1);
    assert.deepEqual(fast.released, [1]);
    assert.equal(fast.timers.size, 0);
    const f = fixture(68, 68);
    f.guard.update(2);
    f.setModifiers(64);
    f.tick();
    assert.deepEqual(f.released, [2]);
    f.setModifiers(68);
    f.guard.update(3);
    f.guard.reset(); // Disable / service-owner change.
    assert.equal(f.timers.size, 0);
    f.guard.update(3);
    assert.equal(f.timers.size, 1);
});

test('no active hold or no known modifier means no polling', () => {
    const f = fixture(0, 0);
    f.guard.update(0);
    f.guard.update(1);
    assert.equal(f.timers.size, 0);
    assert.deepEqual(f.released, []);
});
