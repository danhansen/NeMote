// GNOME stores accelerators as <Modifier>key strings. Only recognize modifiers
// whose state global.get_pointer() exposes directly; unknown syntax disables
// the fallback rather than risking an early stop. Never parse translated labels.
export function commonModifierMask(accelerators, masks) {
    if (!accelerators.length)
        return 0;
    let common = null;
    for (const accelerator of accelerators) {
        const tokens = accelerator.match(/<[^>]+>/g) ?? [];
        if (!tokens.length || accelerator.replace(/<[^>]+>/g, '').includes('<'))
            return 0;
        let mask = 0;
        for (const token of tokens) {
            const value = masks[token.slice(1, -1).toLowerCase()];
            if (!value)
                return 0;
            mask |= value;
        }
        common = common === null ? mask : common & mask;
    }
    // With multiple bindings we don't know which activated. Only watch
    // modifiers required by every alternative, never unrelated held keys.
    return common ?? 0;
}

export class ShortcutReleaseGuard {
    constructor({readModifiers, readMask, schedule, cancel, release}) {
        Object.assign(this, {readModifiers, readMask, schedule, cancel, release});
        this.hold = 0;
        this.source = 0;
    }

    update(hold) {
        if (hold === this.hold)
            return;
        this.reset();
        this.hold = hold;
        if (!hold)
            return;
        const mask = this.readMask();
        if (!mask)
            return;
        const check = () => {
            if ((this.readModifiers() & mask) === mask)
                return true;
            this.source = 0;
            this.release(hold);
            return false;
        };
        // Covers a quick release before the service's StateChanged arrives.
        if (check())
            this.source = this.schedule(check);
    }

    reset() {
        if (this.source)
            this.cancel(this.source);
        this.source = 0;
        this.hold = 0;
    }
}
