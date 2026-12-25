package pl.pvp.recorder;

import com.google.gson.JsonArray;
import com.google.gson.JsonObject;
import net.minecraft.block.BlockState;
import net.minecraft.block.Blocks;
import net.minecraft.client.MinecraftClient;
import net.minecraft.client.network.AbstractClientPlayerEntity;
import net.minecraft.client.option.GameOptions;
import net.minecraft.client.network.ClientPlayerEntity;
import net.minecraft.entity.EquipmentSlot;
import net.minecraft.entity.effect.StatusEffectInstance;
import net.minecraft.item.ItemStack;
import net.minecraft.registry.Registries;
import net.minecraft.registry.entry.RegistryEntry;
import net.minecraft.util.Hand;
import net.minecraft.util.math.BlockPos;
import net.minecraft.util.math.MathHelper;
import net.minecraft.util.math.Vec3d;

import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;

/** Builds one compact JSON tick record from the local client state and raw inputs. */
public final class TickSampler {
    private TickSampler() {
    }

    public static final class State {
        boolean hasPrev = false;
        boolean prevAttack = false;
        boolean prevUse = false;
        float prevYaw = 0f;
        float prevPitch = 0f;

        public void reset() {
            hasPrev = false;
            prevAttack = false;
            prevUse = false;
            prevYaw = 0f;
            prevPitch = 0f;
        }
    }

    public static JsonObject build(MinecraftClient mc, int tick, State st, List<String> chats,
                                   JsonArray mouseEvents) {
        return build(mc, tick, st, chats, mouseEvents, false);
    }

    /** full=true forces inventory, world blocks and nearby players (used for policy observations). */
    public static JsonObject build(MinecraftClient mc, int tick, State st, List<String> chats,
                                   JsonArray mouseEvents, boolean full) {
        ClientPlayerEntity p = mc.player;
        JsonObject o = new JsonObject();
        o.addProperty("t", tick);
        o.addProperty("ts", System.currentTimeMillis());
        o.addProperty("ping", pingMs(mc, p));
        o.add("p", playerJson(p));
        if (full || RecorderConfig.recordInventory) {
            o.add("inv", invJson(p));
        }
        if (full || RecorderConfig.recordWorld) {
            addWorldJson(mc, p, o);
        }
        o.add("ui", uiJson(mc, p));
        o.add("in", inputJson(mc, p, st));
        if (full || RecorderConfig.includeNearbyPlayers) {
            o.add("near", nearbyJson(mc, p));
        }
        if (mouseEvents != null && !mouseEvents.isEmpty()) {
            o.add("mouse", mouseEvents);
        }
        if (chats != null && !chats.isEmpty()) {
            JsonArray arr = new JsonArray();
            for (String s : chats) {
                arr.add(s);
            }
            o.add("chat", arr);
        }
        return o;
    }

    private static JsonObject playerJson(ClientPlayerEntity p) {
        JsonObject j = new JsonObject();
        Vec3d v = p.getVelocity();
        j.add("pos", arr(p.getX(), p.getY(), p.getZ()));
        j.add("vel", arr(v.x, v.y, v.z));
        j.addProperty("yaw", r3(p.getYaw()));
        j.addProperty("pitch", r3(p.getPitch()));
        j.addProperty("hp", r2(p.getHealth()));
        j.addProperty("abs", r2(p.getAbsorptionAmount()));
        j.addProperty("food", p.getHungerManager().getFoodLevel());
        j.addProperty("sat", r2(p.getHungerManager().getSaturationLevel()));
        j.addProperty("atkbar", r3(p.getAttackCooldownProgress(0.5f)));
        j.addProperty("hurt", p.hurtTime);
        j.addProperty("onground", p.isOnGround());
        j.addProperty("sprint", p.isSprinting());
        j.addProperty("sneak", p.isSneaking());
        j.addProperty("using", p.isUsingItem());
        j.addProperty("useticks", p.isUsingItem() ? p.getItemUseTime() : 0);
        j.addProperty("hand", p.getActiveHand() == Hand.OFF_HAND ? 1 : 0);
        j.addProperty("blocking", p.isBlocking());
        j.addProperty("scd", shieldCooldown(p));
        j.addProperty("fire", p.getFireTicks());
        j.addProperty("lava", p.isInLava());
        j.addProperty("onfire", p.isOnFire());
        j.addProperty("water", p.isTouchingWater());
        j.addProperty("swim", p.isSwimming());
        j.addProperty("air", p.getAir());
        JsonArray fx = new JsonArray();
        try {
            for (var e : p.getActiveStatusEffects().entrySet()) {
                RegistryEntry<net.minecraft.entity.effect.StatusEffect> key = e.getKey();
                StatusEffectInstance inst = e.getValue();
                JsonArray a = new JsonArray();
                a.add(Registries.STATUS_EFFECT.getRawId(key.value()));
                a.add(inst.getAmplifier());
                a.add(inst.getDuration());
                fx.add(a);
            }
        } catch (Throwable ignored) {
        }
        j.add("fx", fx);
        return j;
    }

    /** Remaining shield-disable cooldown fraction (0 = ready, 1 = just disabled by an axe hit). */
    private static float shieldCooldown(ClientPlayerEntity p) {
        try {
            float cd = 0f;
            for (ItemStack stack : new ItemStack[]{p.getOffHandStack(), p.getMainHandStack()}) {
                if (stack != null && !stack.isEmpty()
                        && stack.get(net.minecraft.component.DataComponentTypes.BLOCKS_ATTACKS) != null) {
                    cd = Math.max(cd, p.getItemCooldownManager().getCooldownProgress(stack, 0f));
                }
            }
            return (float) r3(cd);
        } catch (Throwable ignored) {
            return 0f;
        }
    }

    private static JsonObject invJson(ClientPlayerEntity p) {
        JsonObject j = new JsonObject();
        int[] ids = new int[41];
        int[] cnt = new int[41];
        int[] dmg = new int[41];
        var inv = p.getInventory();
        for (int i = 0; i < 36; i++) {
            fill(ids, cnt, dmg, i, inv.getStack(i));
        }
        fill(ids, cnt, dmg, 36, p.getOffHandStack());
        EquipmentSlot[] armor = {EquipmentSlot.HEAD, EquipmentSlot.CHEST, EquipmentSlot.LEGS, EquipmentSlot.FEET};
        for (int i = 0; i < 4; i++) {
            fill(ids, cnt, dmg, 37 + i, p.getEquippedStack(armor[i]));
        }
        j.add("ids", intArr(ids));
        j.add("cnt", intArr(cnt));
        j.add("dmg", intArr(dmg));
        j.addProperty("sel", inv.getSelectedSlot());
        return j;
    }

    private static void fill(int[] ids, int[] cnt, int[] dmg, int i, ItemStack s) {
        if (s == null || s.isEmpty()) {
            ids[i] = -1;
            cnt[i] = 0;
            dmg[i] = 0;
        } else {
            ids[i] = Registries.ITEM.getRawId(s.getItem());
            cnt[i] = s.getCount();
            dmg[i] = s.getDamage();
        }
    }

    /**
     * Adds the block grid used by the policy: 3x5x5 non-air flags in the player's frame around the feet,
     * plus a 7x7 surface-height map and a 7x7 lava map (same layout as the older PvpBridge observation).
     */
    private static void addWorldJson(MinecraftClient mc, ClientPlayerEntity p, JsonObject o) {
        if (mc.world == null) {
            return;
        }
        double yaw = Math.toRadians(p.getYaw());
        double fx = -Math.sin(yaw), fz = Math.cos(yaw);
        double rx = -Math.cos(yaw), rz = -Math.sin(yaw);

        JsonArray blocks = new JsonArray();
        JsonArray water = new JsonArray();
        JsonArray lava = new JsonArray();
        JsonArray cobweb = new JsonArray();
        for (int dy = -1; dy <= 1; dy++) {
            for (int f = -2; f <= 2; f++) {
                for (int r = -2; r <= 2; r++) {
                    int x = MathHelper.floor(p.getX() + f * fx + r * rx);
                    int y = MathHelper.floor(p.getY() + dy);
                    int z = MathHelper.floor(p.getZ() + f * fz + r * rz);
                    BlockState state = mc.world.getBlockState(new BlockPos(x, y, z));
                    blocks.add(state.isAir() ? 0 : 1);
                    water.add(state.isOf(Blocks.WATER) ? 1 : 0);
                    lava.add(state.isOf(Blocks.LAVA) ? 1 : 0);
                    cobweb.add(state.isOf(Blocks.COBWEB) ? 1 : 0);
                }
            }
        }
        o.add("blocks", blocks);
        o.add("water", water);
        o.add("lava", lava);
        o.add("cobweb", cobweb);

        int feetY = MathHelper.floor(p.getY() + 0.01);
        JsonArray heights = new JsonArray();
        JsonArray terrainLava = new JsonArray();
        for (int f = -3; f <= 3; f++) {
            for (int r = -3; r <= 3; r++) {
                int x = MathHelper.floor(p.getX() + f * fx + r * rx);
                int z = MathHelper.floor(p.getZ() + f * fz + r * rz);
                int height = -6;
                boolean isLava = false;
                for (int dy = 2; dy >= -5; dy--) {
                    BlockState state = mc.world.getBlockState(new BlockPos(x, feetY + dy, z));
                    if (state.isAir() || state.isOf(Blocks.FIRE)) {
                        continue;
                    }
                    if (state.isOf(Blocks.LAVA)) {
                        isLava = true;
                        height = dy;
                        break;
                    }
                    height = dy + 1;
                    break;
                }
                heights.add(height);
                terrainLava.add(isLava ? 1 : 0);
            }
        }
        JsonArray terrain = new JsonArray();
        for (int i = 0; i < heights.size(); i++) {
            terrain.add(heights.get(i));
        }
        for (int i = 0; i < terrainLava.size(); i++) {
            terrain.add(terrainLava.get(i));
        }
        o.add("terrain", terrain);
    }

    private static JsonObject uiJson(MinecraftClient mc, ClientPlayerEntity p) {
        JsonObject j = new JsonObject();
        String screen = mc.currentScreen == null ? "none" : mc.currentScreen.getClass().getSimpleName();
        j.addProperty("screen", screen);
        int cid = -1, ccnt = 0;
        try {
            if (mc.currentScreen != null && p.currentScreenHandler != null) {
                ItemStack cur = p.currentScreenHandler.getCursorStack();
                if (cur != null && !cur.isEmpty()) {
                    cid = Registries.ITEM.getRawId(cur.getItem());
                    ccnt = cur.getCount();
                }
            }
        } catch (Throwable ignored) {
        }
        j.addProperty("cursor_id", cid);
        j.addProperty("cursor_cnt", ccnt);
        return j;
    }

    private static JsonObject inputJson(MinecraftClient mc, ClientPlayerEntity p, State st) {
        GameOptions opt = mc.options;
        JsonObject j = new JsonObject();
        boolean f = opt.forwardKey.isPressed();
        boolean b = opt.backKey.isPressed();
        boolean l = opt.leftKey.isPressed();
        boolean r = opt.rightKey.isPressed();
        boolean jump = opt.jumpKey.isPressed();
        boolean sprint = opt.sprintKey.isPressed();
        boolean sneak = opt.sneakKey.isPressed();
        boolean atk = opt.attackKey.isPressed();
        boolean use = opt.useKey.isPressed();
        j.addProperty("f", f);
        j.addProperty("b", b);
        j.addProperty("l", l);
        j.addProperty("r", r);
        j.addProperty("jump", jump);
        j.addProperty("sprint", sprint);
        j.addProperty("sneak", sneak);
        j.addProperty("atk", atk);
        j.addProperty("use", use);
        j.addProperty("atk_click", atk && !st.prevAttack);
        j.addProperty("use_click", use && !st.prevUse);
        j.addProperty("drop", opt.dropKey.isPressed());
        j.addProperty("swap", opt.swapHandsKey.isPressed());
        j.addProperty("sel", p.getInventory().getSelectedSlot());
        j.addProperty("yaw", r3(p.getYaw()));
        j.addProperty("pitch", r3(p.getPitch()));
        if (st.hasPrev) {
            j.addProperty("dyaw", r3(MathHelper.wrapDegrees(p.getYaw() - st.prevYaw)));
            j.addProperty("dpitch", r3(p.getPitch() - st.prevPitch));
        } else {
            j.addProperty("dyaw", 0.0);
            j.addProperty("dpitch", 0.0);
        }
        st.prevAttack = atk;
        st.prevUse = use;
        st.prevYaw = p.getYaw();
        st.prevPitch = p.getPitch();
        st.hasPrev = true;
        return j;
    }

    /** Server ping in ms from the tab list entry (0 in singleplayer / when unknown). */
    private static int pingMs(MinecraftClient mc, ClientPlayerEntity p) {
        try {
            if (mc.getNetworkHandler() != null && p != null) {
                var entry = mc.getNetworkHandler().getPlayerListEntry(p.getUuid());
                if (entry != null) {
                    return entry.getLatency();
                }
            }
        } catch (Throwable ignored) {
        }
        return 0;
    }

    private static JsonArray nearbyJson(MinecraftClient mc, ClientPlayerEntity p) {
        JsonArray arr = new JsonArray();
        if (mc.world == null) {
            return arr;
        }
        List<AbstractClientPlayerEntity> list = new ArrayList<>();
        for (AbstractClientPlayerEntity o : mc.world.getPlayers()) {
            if (o != p) {
                list.add(o);
            }
        }
        list.sort(Comparator.comparingDouble(o -> o.squaredDistanceTo(p)));
        int n = 0;
        for (AbstractClientPlayerEntity o : list) {
            double d = o.distanceTo(p);
            if (d > 48.0) {
                break;
            }
            JsonObject q = new JsonObject();
            q.addProperty("name", o.getName().getString());
            q.addProperty("uuid", o.getUuidAsString());
            Vec3d ov = o.getVelocity();
            q.add("pos", arr(o.getX(), o.getY(), o.getZ()));
            q.add("vel", arr(ov.x, ov.y, ov.z));
            q.addProperty("yaw", r3(o.getYaw()));
            q.addProperty("pitch", r3(o.getPitch()));
            q.addProperty("dist", r2(d));
            q.addProperty("onground", o.isOnGround());
            q.addProperty("sprint", o.isSprinting());
            q.addProperty("sneak", o.isSneaking());
            q.addProperty("using", o.isUsingItem());
            q.addProperty("blocking", o.isBlocking());
            q.addProperty("hurt", o.hurtTime);
            q.addProperty("hp", r2(o.getHealth()));
            q.addProperty("main", itemId(o.getMainHandStack()));
            q.addProperty("off", itemId(o.getOffHandStack()));
            q.addProperty("fire", o.getFireTicks());
            q.addProperty("onfire", o.isOnFire());
            arr.add(q);
            if (++n >= 3) {
                break;
            }
        }
        return arr;
    }

    private static int itemId(ItemStack s) {
        return (s == null || s.isEmpty()) ? -1 : Registries.ITEM.getRawId(s.getItem());
    }

    private static JsonArray arr(double a, double b, double c) {
        JsonArray ar = new JsonArray();
        ar.add(r3(a));
        ar.add(r3(b));
        ar.add(r3(c));
        return ar;
    }

    private static JsonArray intArr(int[] v) {
        JsonArray ar = new JsonArray();
        for (int x : v) {
            ar.add(x);
        }
        return ar;
    }

    private static double r2(double v) {
        return Math.round(v * 100.0) / 100.0;
    }

    private static double r3(double v) {
        return Math.round(v * 1000.0) / 1000.0;
    }
}
