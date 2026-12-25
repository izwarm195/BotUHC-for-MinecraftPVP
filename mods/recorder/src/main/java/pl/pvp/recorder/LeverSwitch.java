package pl.pvp.recorder;

import net.minecraft.block.BlockState;
import net.minecraft.block.LeverBlock;
import net.minecraft.client.MinecraftClient;
import net.minecraft.util.math.BlockPos;

/**
 * Singleplayer test-map recording switch.
 *
 * The lever sits at the block position from {@code leverSwitchPos} (default: the recessed floor lever at
 * -397,-61,246 behind the kit console in the Bot test arena). Flipped ON, duels against the bot are
 * auto-recorded; flipped OFF, the active duel recording stops and new duels are left alone.
 * Only active in singleplayer worlds; multiplayer server recording is unchanged.
 */
public final class LeverSwitch {
    private static String cachedSpec;
    private static BlockPos cachedPos;
    private static boolean parseWarned;

    private LeverSwitch() {
    }

    private static synchronized void parse() {
        if (!RecorderConfig.leverSwitch) {
            cachedSpec = null;
            cachedPos = null;
            return;
        }
        String spec = RecorderConfig.leverSwitchPos == null ? "" : RecorderConfig.leverSwitchPos.trim();
        if (spec.equals(cachedSpec)) {
            return;
        }
        cachedSpec = spec;
        cachedPos = null;
        if (spec.isEmpty()) {
            return;
        }
        String[] parts = spec.split("[,\\s]+");
        if (parts.length == 3) {
            try {
                cachedPos = new BlockPos(Integer.parseInt(parts[0]), Integer.parseInt(parts[1]),
                        Integer.parseInt(parts[2]));
                return;
            } catch (NumberFormatException ignored) {
            }
        }
        if (!parseWarned) {
            parseWarned = true;
            PvpRecorderClient.LOG.warn("[pvprecorder] invalid leverSwitchPos '{}', lever switch disabled", spec);
        }
    }

    /** True when a lever position is configured. */
    public static boolean isConfigured() {
        parse();
        return cachedPos != null;
    }

    public static BlockPos pos() {
        parse();
        return cachedPos;
    }

    public static String posString() {
        BlockPos p = pos();
        return p == null ? "<none>" : p.getX() + "," + p.getY() + "," + p.getZ();
    }

    /** True when the switch applies to this client: configured lever and a loaded singleplayer world. */
    public static boolean isAvailable(MinecraftClient mc) {
        return isConfigured() && mc != null && mc.world != null && mc.isInSingleplayer();
    }

    /** True when the configured position actually holds a lever in the current singleplayer world. */
    public static boolean exists(MinecraftClient mc) {
        if (!isAvailable(mc)) {
            return false;
        }
        BlockPos p = pos();
        if (p == null) {
            return false;
        }
        try {
            if (!mc.world.isChunkLoaded(p.getX() >> 4, p.getZ() >> 4)) {
                return false;
            }
            return mc.world.getBlockState(p).getBlock() instanceof LeverBlock;
        } catch (Throwable ignored) {
            return false;
        }
    }

    /** Reads the lever block state; a missing/unloaded/non-lever block counts as OFF. */
    public static boolean isOn(MinecraftClient mc) {
        if (!isAvailable(mc)) {
            return false;
        }
        BlockPos p = pos();
        if (p == null) {
            return false;
        }
        try {
            if (!mc.world.isChunkLoaded(p.getX() >> 4, p.getZ() >> 4)) {
                return false;
            }
            BlockState state = mc.world.getBlockState(p);
            return state.getBlock() instanceof LeverBlock && state.get(LeverBlock.POWERED);
        } catch (Throwable ignored) {
            return false;
        }
    }
}
