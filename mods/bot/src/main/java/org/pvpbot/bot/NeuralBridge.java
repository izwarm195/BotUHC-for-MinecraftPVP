package org.pvpbot.bot;

import carpet.fakes.ServerPlayerInterface;
import carpet.helpers.EntityPlayerActionPack;
import com.google.gson.JsonArray;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import net.minecraft.block.BlockState;
import net.minecraft.block.Blocks;
import net.minecraft.component.DataComponentTypes;
import net.minecraft.component.type.UseEffectsComponent;
import net.minecraft.entity.EquipmentSlot;
import net.minecraft.entity.attribute.EntityAttributes;
import net.minecraft.entity.effect.StatusEffectInstance;
import net.minecraft.entity.effect.StatusEffects;
import net.minecraft.item.BlockItem;
import net.minecraft.item.Item;
import net.minecraft.item.ItemStack;
import net.minecraft.item.Items;
import net.minecraft.registry.Registries;
import net.minecraft.registry.tag.ItemTags;
import net.minecraft.server.MinecraftServer;
import net.minecraft.server.network.ServerPlayerEntity;
import net.minecraft.util.Hand;
import net.minecraft.util.Identifier;
import net.minecraft.util.hit.BlockHitResult;
import net.minecraft.util.hit.HitResult;
import net.minecraft.util.math.BlockPos;
import net.minecraft.util.math.Box;
import net.minecraft.util.math.MathHelper;
import net.minecraft.util.math.Vec3d;
import net.minecraft.world.RaycastContext;
import org.pvpbot.PvpBotMod;

import java.io.BufferedReader;
import java.io.BufferedWriter;
import java.io.IOException;
import java.io.InputStreamReader;
import java.io.OutputStreamWriter;
import java.net.InetSocketAddress;
import java.net.Socket;
import java.net.SocketTimeoutException;
import java.nio.charset.StandardCharsets;
import java.util.HashMap;
import java.util.Map;
import java.util.Optional;

/**
 * Neural bridge: a Carpet fake player controlled tick-by-tick by a Python policy over a local TCP socket.
 *
 * <p>Protocol (one JSON object per line; the mod is the TCP client, Python is the server on 127.0.0.1:port):
 * <pre>
 *   mod    -&gt; python : {"type":"hello","bot":"Bot1","items":{id:name},"effects":{id:name}}
 *                      {"type":"reset"}                                                     new duel / reconnect
 *                      {"type":"obs","id":N,"p":{...},"inv":{...},"blocks":[...],"near":[...],"ui":{...}}
 *   python -&gt; mod    : {"id":N,"a":[10 action indices]}   one action per head, applied on the next tick
 * </pre>
 *
 * <p>The observation is sampled at END_SERVER_TICK (post-action state) and the action is applied at
 * START_SERVER_TICK of the next tick. The observation schema matches pvprecorder / the 26.3 training bridge.
 */
public final class NeuralBridge {
    private static final int DEFAULT_PORT = 25598;
    private static final float[] YAW_BINS = {-45, -30, -20, -12, -6, -3, -1, 0, 1, 3, 6, 12, 20, 30, 45};
    private static final float[] PITCH_BINS = {-20, -10, -5, -2, 0, 2, 5, 10, 20};
    private static final Map<String, State> STATES = new HashMap<>();
    private static String registryItemsJson = null;
    private static String registryEffectsJson = null;

    private NeuralBridge() {
    }

    private static final class State {
        int port = DEFAULT_PORT;
        boolean paused = false;
        boolean resetPending = true;
        Socket socket;
        BufferedReader in;
        BufferedWriter out;
        int[] pending = null;
        boolean useHeld = false;
        boolean attackHeld = false;
        int timeouts = 0;
        int connectCooldown = 0;
        int connectLogs = 0;
        int seq = 0;
        int useTick = 0;
        boolean resetSlot = true;
    }

    /** Starts (or re-enables) neural control of a bot on the given local port. */
    public static void enable(String botName, int port) {
        State state = STATES.computeIfAbsent(botName, key -> new State());
        state.port = port;
        state.paused = false;
        state.resetPending = true;
        state.pending = null;
        state.useHeld = false;
        state.useTick = 0;
        state.attackHeld = false;
        state.timeouts = 0;
        state.connectCooldown = 0;
        state.connectLogs = 0;
        state.resetSlot = true;
        log("neural control enabled for " + botName + " (port " + port + ")");
    }

    /** Asks Python to start a fresh episode on the next observation: clears the context window and resets the
     *  match-tick input to 0 (used by the test map whenever a new duel starts). */
    public static void reset(String botName, MinecraftServer server) {
        State state = STATES.get(botName);
        if (state == null) {
            return;
        }
        state.resetPending = true;
        state.pending = null;
        state.useHeld = false;
        state.useTick = 0;
        state.attackHeld = false;
        state.resetSlot = true;
        ServerPlayerEntity bot = server != null ? BotRegistry.getBot(server, botName) : null;
        if (bot != null) {
            clearControls(bot);
        }
        log("neural episode reset requested for " + botName);
    }

    /** Pauses neural control: disconnects and releases all inputs (the bot stays in the world). */
    public static void pause(String botName, MinecraftServer server) {
        State state = STATES.get(botName);
        if (state == null) {
            return;
        }
        state.paused = true;
        disconnect(state);
        state.pending = null;
        state.useHeld = false;
        state.useTick = 0;
        state.attackHeld = false;
        ServerPlayerEntity bot = server != null ? BotRegistry.getBot(server, botName) : null;
        if (bot != null) {
            clearControls(bot);
        }
        log("neural control paused for " + botName);
    }

    /** Stops tracking a bot entirely (bot removed / died). */
    public static void remove(String botName, MinecraftServer server) {
        State state = STATES.remove(botName);
        if (state != null) {
            disconnect(state);
            ServerPlayerEntity bot = server != null ? BotRegistry.getBot(server, botName) : null;
            if (bot != null) {
                clearControls(bot);
            }
        }
    }

    /** Releases every connection and control state (server stopping). */
    public static void clear() {
        for (State state : STATES.values()) {
            disconnect(state);
        }
        STATES.clear();
    }

    /** Called at START_SERVER_TICK: apply the action computed from the previous tick's observation. */
    public static void onStartTick(MinecraftServer server) {
        for (Map.Entry<String, State> entry : STATES.entrySet()) {
            String name = entry.getKey();
            State state = entry.getValue();
            ServerPlayerEntity bot = BotRegistry.getBot(server, name);
            if (bot == null || !bot.isAlive()) {
                continue;
            }
            if (state.paused) {
                clearControls(bot);
                resetActionFlags(state);
                continue;
            }
            if (state.resetSlot) {
                try {
                    if (bot.isUsingItem()) {
                        bot.stopUsingItem();
                    }
                    bot.getInventory().setSelectedSlot(0); // training kit: slot 0 = main weapon
                    resetActionFlags(state);
                    log("selected slot reset to 0 for " + name);
                } catch (Throwable ignored) {
                }
                state.resetSlot = false;
            }
            if (state.pending != null) {
                try {
                    applyAction(server, bot, state, state.pending);
                } catch (Throwable t) {
                    log("applyAction failed: " + t);
                }
                state.pending = null;
            } else {
                clearControls(bot);
                resetActionFlags(state);
            }
        }
    }

    /** Called at END_SERVER_TICK: send this tick's observation and receive the next action. */
    public static void onEndTick(MinecraftServer server) {
        for (Map.Entry<String, State> entry : STATES.entrySet()) {
            String name = entry.getKey();
            State state = entry.getValue();
            if (state.paused) {
                continue;
            }
            ServerPlayerEntity bot = BotRegistry.getBot(server, name);
            if (bot == null || !bot.isAlive()) {
                disconnect(state);
                continue;
            }
            if (!ensureConnected(state, name)) {
                clearControls(bot);
                continue;
            }
            try {
                if (state.resetPending) {
                    sendLine(state, "{\"type\":\"reset\"}");
                    state.resetPending = false;
                }
                int obsId = ++state.seq;
                JsonObject obs = buildObs(server, bot);
                obs.addProperty("id", obsId);
                sendLine(state, obs.toString());
                JsonObject response = readResponse(state, obsId);
                if (response == null) {
                    state.timeouts++;
                    if (state.timeouts >= 5) {
                        log("python timeout x5, disconnecting " + name);
                        disconnect(state);
                    }
                    clearControls(bot);
                    continue;
                }
                state.timeouts = 0;
                JsonArray array = response.getAsJsonArray("a");
                int[] action = new int[10];
                for (int i = 0; i < 10; i++) {
                    action[i] = array.get(i).getAsInt();
                }
                state.pending = action;
            } catch (Exception ex) {
                log("io error (" + name + "): " + ex.getClass().getSimpleName() + ": " + ex.getMessage());
                disconnect(state);
                clearControls(bot);
            }
        }
    }

    private static void resetActionFlags(State state) {
        state.useHeld = false;
        state.useTick = 0;
        state.attackHeld = false;
    }

    // ------------------------------------------------------------------ connection

    private static boolean ensureConnected(State state, String botName) {
        if (state.socket != null && state.socket.isConnected() && !state.socket.isClosed()) {
            return true;
        }
        if (state.connectCooldown > 0) {
            state.connectCooldown--;
            return false;
        }
        try {
            Socket socket = new Socket();
            socket.connect(new InetSocketAddress("127.0.0.1", state.port), 150);
            socket.setTcpNoDelay(true);
            socket.setSoTimeout(150);
            state.socket = socket;
            state.in = new BufferedReader(new InputStreamReader(socket.getInputStream(), StandardCharsets.UTF_8));
            state.out = new BufferedWriter(new OutputStreamWriter(socket.getOutputStream(), StandardCharsets.UTF_8));
            state.resetPending = true;
            state.timeouts = 0;
            resetActionFlags(state);
            state.pending = null;
            if (registryItemsJson == null) {
                buildRegistryJson();
            }
            sendLine(state, "{\"type\":\"hello\",\"bot\":\"" + botName + "\",\"items\":" + registryItemsJson
                    + ",\"effects\":" + registryEffectsJson + "}");
            log("connected to python on port " + state.port + " for " + botName);
            return true;
        } catch (IOException ex) {
            state.connectCooldown = 10;
            if (state.connectLogs < 3) {
                state.connectLogs++;
                log("python not reachable on 127.0.0.1:" + state.port + " (" + ex.getMessage() + ") - retrying");
            }
            disconnect(state);
            return false;
        }
    }

    private static void disconnect(State state) {
        try {
            if (state.out != null) {
                state.out.close();
            }
        } catch (Exception ignored) {
        }
        try {
            if (state.in != null) {
                state.in.close();
            }
        } catch (Exception ignored) {
        }
        try {
            if (state.socket != null) {
                state.socket.close();
            }
        } catch (Exception ignored) {
        }
        state.socket = null;
        state.in = null;
        state.out = null;
        state.pending = null;
        state.attackHeld = false;
    }

    private static void sendLine(State state, String line) throws IOException {
        state.out.write(line);
        state.out.write('\n');
        state.out.flush();
    }

    /** Reads response lines until one carries the current observation id (stale replies from earlier timeouts are skipped). */
    private static JsonObject readResponse(State state, int expectedId) throws IOException {
        for (int tries = 0; tries < 3; tries++) {
            String line;
            try {
                line = state.in.readLine();
            } catch (SocketTimeoutException te) {
                return null;
            }
            if (line == null) {
                return null;
            }
            try {
                JsonObject response = JsonParser.parseString(line).getAsJsonObject();
                if (response.has("id") && response.get("id").getAsInt() != expectedId) {
                    continue;
                }
                if (response.has("a")) {
                    return response;
                }
            } catch (Exception ignored) {
            }
        }
        return null;
    }

    private static void buildRegistryJson() {
        JsonObject items = new JsonObject();
        for (Item item : Registries.ITEM) {
            if (item == null) {
                continue;
            }
            int id = Registries.ITEM.getRawId(item);
            Identifier key = Registries.ITEM.getId(item);
            if (key != null) {
                items.addProperty(Integer.toString(id), key.toString());
            }
        }
        JsonObject effects = new JsonObject();
        for (var effect : Registries.STATUS_EFFECT) {
            if (effect == null) {
                continue;
            }
            int id = Registries.STATUS_EFFECT.getRawId(effect);
            Identifier key = Registries.STATUS_EFFECT.getId(effect);
            if (key != null) {
                effects.addProperty(Integer.toString(id), key.toString());
            }
        }
        registryItemsJson = items.toString();
        registryEffectsJson = effects.toString();
    }

    // ------------------------------------------------------------------ observation

    private static int rawItemId(ItemStack stack) {
        if (stack == null || stack.isEmpty()) {
            return -1;
        }
        return Registries.ITEM.getRawId(stack.getItem());
    }

    private static JsonObject buildObs(MinecraftServer server, ServerPlayerEntity bot) {
        JsonObject obs = new JsonObject();
        obs.addProperty("type", "obs");

        // ---- self state p ----
        JsonObject p = new JsonObject();
        Vec3d pos = new Vec3d(bot.getX(), bot.getY(), bot.getZ());
        Vec3d vel = bot.getVelocity();
        p.add("pos", arr3(pos.x, pos.y, pos.z));
        p.add("vel", arr3(vel.x, vel.y, vel.z));
        p.addProperty("yaw", bot.getYaw());
        p.addProperty("pitch", bot.getPitch());
        p.addProperty("hp", bot.getHealth());
        p.addProperty("abs", bot.getAbsorptionAmount());
        p.addProperty("food", bot.getHungerManager().getFoodLevel());
        p.addProperty("sat", bot.getHungerManager().getSaturationLevel());
        p.addProperty("atkbar", bot.getAttackCooldownProgress(0.5f));
        p.addProperty("hurt", bot.hurtTime);
        p.addProperty("onground", bot.isOnGround());
        p.addProperty("sprint", bot.isSprinting());
        p.addProperty("sneak", bot.isSneaking());
        p.addProperty("using", bot.isUsingItem());
        p.addProperty("useticks", bot.isUsingItem() ? bot.getItemUseTime() : 0);
        p.addProperty("hand", bot.getActiveHand() == Hand.OFF_HAND ? 1 : 0);
        p.addProperty("blocking", bot.isBlocking());
        p.addProperty("scd", shieldCooldown(bot));
        p.addProperty("fire", bot.getFireTicks());
        p.addProperty("lava", bot.isInLava());
        p.addProperty("onfire", bot.isOnFire());
        p.addProperty("water", bot.isTouchingWater());
        p.addProperty("swim", bot.isSwimming());
        p.addProperty("air", bot.getAir());
        JsonArray fx = new JsonArray();
        try {
            for (StatusEffectInstance instance : bot.getStatusEffects()) {
                JsonArray effect = new JsonArray();
                effect.add(Registries.STATUS_EFFECT.getRawId(instance.getEffectType().value()));
                effect.add(instance.getAmplifier());
                effect.add(instance.getDuration());
                fx.add(effect);
            }
        } catch (Throwable ignored) {
        }
        p.add("fx", fx);
        obs.add("p", p);

        // ---- inventory 41 slots: 0-35 main, 36 offhand, 37-40 armor ----
        JsonObject inv = new JsonObject();
        int[] ids = new int[41];
        int[] counts = new int[41];
        int[] damage = new int[41];
        for (int i = 0; i < 36; i++) {
            fillSlot(bot.getInventory().getStack(i), i, ids, counts, damage);
        }
        fillSlot(bot.getOffHandStack(), 36, ids, counts, damage);
        fillSlot(bot.getEquippedStack(EquipmentSlot.HEAD), 37, ids, counts, damage);
        fillSlot(bot.getEquippedStack(EquipmentSlot.CHEST), 38, ids, counts, damage);
        fillSlot(bot.getEquippedStack(EquipmentSlot.LEGS), 39, ids, counts, damage);
        fillSlot(bot.getEquippedStack(EquipmentSlot.FEET), 40, ids, counts, damage);
        inv.add("ids", intArr(ids));
        inv.add("cnt", intArr(counts));
        inv.add("dmg", intArr(damage));
        inv.addProperty("sel", bot.getInventory().getSelectedSlot());
        obs.add("inv", inv);

        // ---- world block grid (same schema / layout as pvprecorder TickSampler.addWorldJson) ----
        addWorldJson(bot, obs);

        // ---- nearest real player (opponent) ----
        JsonArray near = new JsonArray();
        ServerPlayerEntity target = findTarget(server, bot);
        if (target != null) {
            JsonObject o = new JsonObject();
            o.addProperty("name", target.getName().getString());
            o.addProperty("uuid", target.getUuidAsString());
            Vec3d targetPos = new Vec3d(target.getX(), target.getY(), target.getZ());
            Vec3d targetVel = target.getVelocity();
            o.add("pos", arr3(targetPos.x, targetPos.y, targetPos.z));
            o.add("vel", arr3(targetVel.x, targetVel.y, targetVel.z));
            o.addProperty("yaw", target.getYaw());
            o.addProperty("pitch", target.getPitch());
            o.addProperty("dist", bot.distanceTo(target));
            o.addProperty("onground", target.isOnGround());
            o.addProperty("sprint", target.isSprinting());
            o.addProperty("sneak", target.isSneaking());
            o.addProperty("using", target.isUsingItem());
            o.addProperty("blocking", target.isBlocking());
            o.addProperty("hurt", target.hurtTime);
            o.addProperty("hp", target.getHealth());
            o.addProperty("main", rawItemId(target.getMainHandStack()));
            o.addProperty("off", rawItemId(target.getOffHandStack()));
            o.addProperty("fire", target.getFireTicks());
            o.addProperty("onfire", target.isOnFire());
            near.add(o);
        }
        obs.add("near", near);

        JsonObject ui = new JsonObject();
        ui.addProperty("screen", "none");
        ui.addProperty("cursor_id", -1);
        ui.addProperty("cursor_cnt", 0);
        obs.add("ui", ui);
        return obs;
    }

    /** Remaining shield-disable cooldown fraction (0 = ready, 1 = just disabled by an axe hit). */
    private static float shieldCooldown(ServerPlayerEntity bot) {
        try {
            float cooldown = 0.0f;
            for (ItemStack stack : new ItemStack[]{bot.getOffHandStack(), bot.getMainHandStack()}) {
                if (stack != null && !stack.isEmpty() && stack.get(DataComponentTypes.BLOCKS_ATTACKS) != null) {
                    cooldown = Math.max(cooldown, bot.getItemCooldownManager().getCooldownProgress(stack, 0f));
                }
            }
            return cooldown;
        } catch (Throwable ignored) {
            return 0.0f;
        }
    }

    /** World block grid used by the policy: 3x5x5 non-air / water / lava / cobweb flags in the player's frame
     *  around the feet plus a 7x7 surface-height map and 7x7 lava map (same layout as pvprecorder TickSampler). */
    private static void addWorldJson(ServerPlayerEntity player, JsonObject obs) {
        double yaw = Math.toRadians(player.getYaw());
        double forwardX = -Math.sin(yaw);
        double forwardZ = Math.cos(yaw);
        double rightX = -Math.cos(yaw);
        double rightZ = -Math.sin(yaw);

        JsonArray blocks = new JsonArray();
        JsonArray water = new JsonArray();
        JsonArray lava = new JsonArray();
        JsonArray cobweb = new JsonArray();
        for (int dy = -1; dy <= 1; dy++) {
            for (int f = -2; f <= 2; f++) {
                for (int r = -2; r <= 2; r++) {
                    int x = MathHelper.floor(player.getX() + f * forwardX + r * rightX);
                    int y = MathHelper.floor(player.getY() + dy);
                    int z = MathHelper.floor(player.getZ() + f * forwardZ + r * rightZ);
                    BlockState state = player.getEntityWorld().getBlockState(new BlockPos(x, y, z));
                    blocks.add(state.isAir() ? 0 : 1);
                    // Block identity: matches every water blockstate, so flowing water (level 1-7) and falling
                    // water count as water, not only source blocks.
                    water.add(state.isOf(Blocks.WATER) ? 1 : 0);
                    lava.add(state.isOf(Blocks.LAVA) ? 1 : 0);
                    cobweb.add(state.isOf(Blocks.COBWEB) ? 1 : 0);
                }
            }
        }
        obs.add("blocks", blocks);
        obs.add("water", water);
        obs.add("lava", lava);
        obs.add("cobweb", cobweb);

        int feetY = MathHelper.floor(player.getY() + 0.01);
        JsonArray terrain = new JsonArray();
        JsonArray terrainLava = new JsonArray();
        for (int f = -3; f <= 3; f++) {
            for (int r = -3; r <= 3; r++) {
                int x = MathHelper.floor(player.getX() + f * forwardX + r * rightX);
                int z = MathHelper.floor(player.getZ() + f * forwardZ + r * rightZ);
                int height = -6;
                boolean isLava = false;
                for (int dy = 2; dy >= -5; dy--) {
                    BlockState state = player.getEntityWorld().getBlockState(new BlockPos(x, feetY + dy, z));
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
                terrain.add(height);
                terrainLava.add(isLava ? 1 : 0);
            }
        }
        for (int i = 0; i < terrainLava.size(); i++) {
            terrain.add(terrainLava.get(i));
        }
        obs.add("terrain", terrain);
    }

    private static void fillSlot(ItemStack stack, int slot, int[] ids, int[] counts, int[] damage) {
        if (stack == null || stack.isEmpty()) {
            ids[slot] = -1;
            counts[slot] = 0;
            damage[slot] = 0;
        } else {
            ids[slot] = Registries.ITEM.getRawId(stack.getItem());
            counts[slot] = stack.getCount();
            damage[slot] = stack.getDamage();
        }
    }

    private static JsonArray arr3(double a, double b, double c) {
        JsonArray array = new JsonArray();
        array.add(a);
        array.add(b);
        array.add(c);
        return array;
    }

    private static JsonArray intArr(int[] values) {
        JsonArray array = new JsonArray();
        for (int value : values) {
            array.add(value);
        }
        return array;
    }

    private static ServerPlayerEntity findTarget(MinecraftServer server, ServerPlayerEntity bot) {
        ServerPlayerEntity best = null;
        double bestDistanceSq = 48.0 * 48.0;
        for (ServerPlayerEntity player : server.getPlayerManager().getPlayerList()) {
            if (player == bot) {
                continue;
            }
            if (BotRegistry.isTracked(player.getName().getString())) {
                continue;
            }
            if (!player.isAlive() || player.isSpectator()) {
                continue;
            }
            if (player.getEntityWorld() != bot.getEntityWorld()) {
                continue;
            }
            double distanceSq = bot.squaredDistanceTo(player);
            if (distanceSq < bestDistanceSq) {
                bestDistanceSq = distanceSq;
                best = player;
            }
        }
        return best;
    }

    // ------------------------------------------------------------------ action application

    private static void clearControls(ServerPlayerEntity bot) {
        try {
            if (bot instanceof ServerPlayerInterface playerInterface) {
                EntityPlayerActionPack actionPack = playerInterface.getActionPack();
                actionPack.setForward(0f);
                actionPack.setStrafing(0f);
                actionPack.setSneaking(false);
                actionPack.setSprinting(false);
            }
            bot.forwardSpeed = 0f;
            bot.sidewaysSpeed = 0f;
            bot.setJumping(false);
            if (bot.isUsingItem()) {
                bot.stopUsingItem();
            }
        } catch (Throwable ignored) {
        }
    }

    private static void applyAction(MinecraftServer server, ServerPlayerEntity bot, State state, int[] action) {
        int move = MathHelper.clamp(action[0], 0, 8);
        float forward = move / 3 - 1;
        float strafe = move % 3 - 1;
        boolean jump = action[1] == 1;
        boolean sprint = action[2] == 1;
        boolean attack = action[3] == 1;
        boolean sneak = action[4] == 1;
        float deltaYaw = YAW_BINS[MathHelper.clamp(action[5], 0, YAW_BINS.length - 1)];
        float deltaPitch = PITCH_BINS[MathHelper.clamp(action[6], 0, PITCH_BINS.length - 1)];
        int slot = action[7];
        int right = action[8];
        int inventoryMove = action[9];

        // Inventory move (vanilla "hover item + press hotbar key" macro): 1 + src*9 + dst swaps inventory slot
        // src (0-35: hotbar 0-8, main 9-35) with hotbar slot dst (0-8). Applied first so a same-tick slot
        // switch below can select the newly swapped-in item.
        if (inventoryMove >= 1) {
            int code = inventoryMove - 1;
            int src = code / 9;
            int dst = code % 9;
            if (src >= 0 && src < 36 && dst >= 0 && dst < 9 && src != dst) {
                if (bot.isUsingItem() && bot.getActiveHand() == Hand.MAIN_HAND
                        && (src == bot.getInventory().getSelectedSlot() || dst == bot.getInventory().getSelectedSlot())) {
                    bot.stopUsingItem();
                }
                ItemStack sourceStack = bot.getInventory().getStack(src);
                ItemStack destinationStack = bot.getInventory().getStack(dst);
                bot.getInventory().setStack(src, destinationStack);
                bot.getInventory().setStack(dst, sourceStack);
                log("inv_move " + src + " <-> " + dst + " for " + bot.getName().getString());
            }
        }

        // Slot switch (vanilla: switching the hotbar slot only cancels item use when the main hand is in use).
        if (slot >= 1 && slot <= 9) {
            int index = slot - 1;
            if (bot.getInventory().getSelectedSlot() != index) {
                if (bot.isUsingItem() && bot.getActiveHand() == Hand.MAIN_HAND) {
                    bot.stopUsingItem();
                }
                bot.getInventory().setSelectedSlot(index);
            }
        }

        // Rotation.
        float yaw = MathHelper.wrapDegrees(bot.getYaw() + deltaYaw);
        float pitch = MathHelper.clamp(bot.getPitch() + deltaPitch, -90f, 90f);
        bot.setYaw(yaw);
        bot.setPitch(pitch);
        bot.setHeadYaw(yaw);

        // Right button: 0 keep, 1 press, 2 release (processed before movement so this tick's using state
        // already drives the item-use speed multiplier, like the client's keybind handling before the tick).
        // A block goes onto the face under the crosshair on the press edge and every 4 ticks while held; other
        // items are used once (a shield falls back to the off hand) and keep being used while the button is held.
        boolean useWasHeld = state.useHeld;
        if (right == 1) {
            state.useHeld = true;
        } else if (right == 2) {
            state.useHeld = false;
        }
        if (state.useHeld) {
            state.useTick++;
            ItemStack main = bot.getMainHandStack();
            if (main.getItem() instanceof BlockItem) {
                if (!useWasHeld || state.useTick % 4 == 0) {
                    useBlock(bot, main);
                }
            } else if (!bot.isUsingItem()) {
                var result = bot.interactionManager.interactItem(bot, bot.getEntityWorld(), main, Hand.MAIN_HAND);
                if (!result.isAccepted() && bot.getOffHandStack().isOf(Items.SHIELD)) {
                    bot.interactionManager.interactItem(bot, bot.getEntityWorld(), bot.getOffHandStack(), Hand.OFF_HAND);
                }
            }
        } else {
            state.useTick = 0;
            if (bot.isUsingItem()) {
                bot.stopUsingItem();
            }
        }

        // Movement: mirror the vanilla client input pipeline (LocalPlayer.applyInput / modifyInput + sprint state
        // machine). Carpet's action pack copies forward/strafing into forwardSpeed/sidewaysSpeed at the head of
        // ServerPlayerEntity.tick and LivingEntity.applyMovementInput then applies the 0.98 input damping, so the
        // scaling below is exactly what the client's modifyInput() applies on top of the raw key state.
        float inputForward = forward;
        float inputStrafe = strafe;
        if (inputForward != 0f && inputStrafe != 0f) {
            // KeyboardInput normalises the move vector: diagonals are unit length.
            inputForward *= 0.70710678f;
            inputStrafe *= 0.70710678f;
        }
        boolean usingItem = bot.isUsingItem();
        UseEffectsComponent useEffects = bot.getActiveItem()
                .getOrDefault(DataComponentTypes.USE_EFFECTS, UseEffectsComponent.DEFAULT);
        if (usingItem && !bot.hasVehicle()) {
            float multiplier = useEffects.speedMultiplier();
            inputForward *= multiplier;
            inputStrafe *= multiplier;
        }
        boolean flying = bot.getAbilities().flying;
        boolean movingSlowly = (!flying && !bot.isSwimming() && !bot.hasVehicle() && sneak)
                || sneak || bot.isCrawling() || bot.isInSwimmingPose();
        if (movingSlowly) {
            float slow = (float) bot.getAttributeValue(EntityAttributes.SNEAKING_SPEED);
            inputForward *= slow;
            inputStrafe *= slow;
        }

        // Sprint state: identical start/stop conditions to the vanilla client.
        boolean sprinting = bot.isSprinting();
        boolean forwardImpulse = forward > 0f;
        boolean sprintPossible = bot.hasVehicle() || bot.getHungerManager().canSprint()
                || bot.getAbilities().allowFlying || flying;
        boolean slowDueToUsing = usingItem && !useEffects.canSprint();
        boolean underwater = bot.isSubmergedInWater();
        boolean canStartSprinting = !sprinting && forwardImpulse && sprintPossible && !slowDueToUsing
                && (!bot.isGliding() || underwater) && (!movingSlowly || underwater);
        if (canStartSprinting && sprint) {
            sprinting = true;
        }
        if (sprinting) {
            if (bot.isSwimming()) {
                boolean swimPossible = bot.hasVehicle() || bot.getHungerManager().canSprint()
                        || bot.getAbilities().allowFlying || flying;
                if (!swimPossible || !bot.isTouchingWater() || (!forwardImpulse && !bot.isOnGround() && !sneak)) {
                    sprinting = false;
                }
            } else if (!sprintPossible || !forwardImpulse || bot.horizontalCollision) {
                sprinting = false;
            }
        }

        if (bot instanceof ServerPlayerInterface playerInterface) {
            EntityPlayerActionPack actionPack = playerInterface.getActionPack();
            // Keep Carpet's own sneak flag off: the SNEAKING_SPEED attribute is applied above, not by the action pack.
            actionPack.setSneaking(false);
            actionPack.setForward(inputForward);
            actionPack.setStrafing(inputStrafe);
            if (sprinting != bot.isSprinting()) {
                actionPack.setSprinting(sprinting);
            }
        }
        bot.setSneaking(sneak);
        bot.setJumping(jump);

        // Attack (left click): the vanilla client only calls doAttack on a fresh press edge (KeyBinding.wasPressed)
        // and refuses the click while the item's minimum attack charge is not reached or while the player is using
        // an item (shield raised, eating, drawing a bow); holding the button never repeats entity attacks. The
        // training bridge applies the same rule, so the attack head is trained with those clicks ignored.
        // Enforcing it here matters for shield-breaking: with the shield as the active item the axe is not the
        // active-or-main-hand stack, so vanilla never starts the defender's 5 s shield cooldown. The policy head is
        // trained on the raw held-key state, so consecutive attack=1 ticks are one held press - fire only on the
        // 0 -> 1 edge and only when charged.
        boolean attackPress = attack && !state.attackHeld;
        state.attackHeld = attack;
        if (attackPress && !bot.isUsingItem()) {
            ItemStack main = bot.getMainHandStack();
            if (bot.isBelowMinimumAttackCharge(main, 0)) {
                log("attack click ignored: below minimum attack charge (" + bot.getAttackCooldownProgress(0.5f) + ")");
            } else {
                ServerPlayerEntity target = findTarget(server, bot);
                if (target != null && bot.distanceTo(target) <= 6.0 && canHitEntity(bot, target)) {
                    // The sequence policy's slot head is trained on sparse human hotbar switches and sometimes
                    // attacks a raised shield with the sword. A sword can never disable a shield, so use the
                    // axe for this click (the kit keeps it in hotbar slot 0). This only changes the weapon of an
                    // attack the policy already decided to make; movement/timing still come from the policy.
                    if (target.isBlocking() && !bot.getMainHandStack().isIn(ItemTags.AXES)) {
                        int axeSlot = findHotbarAxe(bot);
                        if (axeSlot >= 0) {
                            bot.getInventory().setSelectedSlot(axeSlot);
                            log("shield-break axe selected (slot " + axeSlot + ") for " + target.getName().getString());
                        }
                    }
                    // Carpet fake players do not reliably carry fallDistance into the server-side attack call,
                    // so a falling attack that the policy timed for a crit would land as a normal hit. Mirror the
                    // rule-based AI: only when this is a legal falling crit (vanilla gives crit iff fallDistance > 0,
                    // not on ground, not sprinting, no water/climb/vehicle/blindness and charge > 0.9) force it.
                    if (!bot.isOnGround() && !bot.isSprinting() && bot.getVelocity().y < 0.0
                            && !bot.isTouchingWater() && !bot.isClimbing() && !bot.hasVehicle()
                            && !bot.hasStatusEffect(StatusEffects.BLINDNESS)
                            && bot.getAttackCooldownProgress(0.5f) > 0.9f) {
                        bot.fallDistance = Math.max(bot.fallDistance, 1.0f);
                    }
                    bot.attack(target);
                    bot.swingHand(Hand.MAIN_HAND, true);
                    bot.resetTicksSinceLastAttack();
                    bot.updateLastActionTime();
                } else {
                    if (target != null && bot.distanceTo(target) <= 6.0) {
                        log("attack click blocked: no clear line of sight to " + target.getName().getString());
                    }
                    bot.swingHand(Hand.MAIN_HAND, true);
                }
            }
        }
    }

    /** One block use: place the held block on the face under the crosshair, like {@code Minecraft.doItemUse}. */
    private static void useBlock(ServerPlayerEntity bot, ItemStack stack) {
        Vec3d eye = bot.getEyePos();
        Vec3d end = eye.add(bot.getRotationVector().multiply(bot.getBlockInteractionRange()));
        BlockHitResult hit = bot.getEntityWorld().raycast(new RaycastContext(
                eye, end, RaycastContext.ShapeType.OUTLINE, RaycastContext.FluidHandling.NONE, bot));
        if (hit.getType() != HitResult.Type.BLOCK) {
            return;
        }
        int before = stack.getCount();
        var result = bot.interactionManager.interactBlock(bot, bot.getEntityWorld(), stack, Hand.MAIN_HAND, hit);
        if (!result.isAccepted()) {
            return;
        }
        bot.swingHand(Hand.MAIN_HAND, true);
        if (stack.getCount() < before) {
            log("placed " + stack.getName().getString() + " at " + hit.getBlockPos().toShortString()
                    + " (" + stack.getCount() + " left) for " + bot.getName().getString());
        }
    }

    private static int findHotbarAxe(ServerPlayerEntity bot) {
        for (int i = 0; i < 9; i++) {
            if (bot.getInventory().getStack(i).isIn(ItemTags.AXES)) {
                return i;
            }
        }
        return -1;
    }

    /** Client-side attack pick: ray along the view vector (the crosshair) up to the entity interaction range; the
     *  target hitbox is inflated by its targeting margin and a block hit before the hitbox blocks the attack.
     *  Aiming at any part of the target counts, not only its centre. */
    private static boolean canHitEntity(ServerPlayerEntity bot, ServerPlayerEntity target) {
        double reach = bot.getEntityInteractionRange();
        Vec3d eye = bot.getEyePos();
        Vec3d end = eye.add(bot.getRotationVector().multiply(reach));
        Box box = target.getBoundingBox().expand(target.getTargetingMargin());
        if (box.contains(eye)) {
            return true;
        }
        Optional<Vec3d> hit = box.raycast(eye, end);
        if (hit.isEmpty()) {
            return false;
        }
        BlockHitResult blockHit = bot.getEntityWorld().raycast(new RaycastContext(
                eye, end, RaycastContext.ShapeType.OUTLINE, RaycastContext.FluidHandling.NONE, bot));
        return blockHit.getType() != HitResult.Type.BLOCK
                || blockHit.getPos().squaredDistanceTo(eye) > hit.get().squaredDistanceTo(eye);
    }

    private static void log(String message) {
        PvpBotMod.LOGGER.info("[neural] {}", message);
    }
}
