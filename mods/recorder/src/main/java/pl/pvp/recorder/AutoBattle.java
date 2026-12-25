package pl.pvp.recorder;

import com.google.gson.JsonArray;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import net.minecraft.client.MinecraftClient;
import net.minecraft.client.gui.screen.GameMenuScreen;
import net.minecraft.client.network.ClientPlayerEntity;
import net.minecraft.client.option.GameOptions;
import net.minecraft.client.option.KeyBinding;
import net.minecraft.entity.Entity;
import net.minecraft.entity.effect.StatusEffect;
import net.minecraft.entity.player.PlayerEntity;
import net.minecraft.item.Item;
import net.minecraft.network.packet.c2s.play.UpdateSelectedSlotC2SPacket;
import net.minecraft.registry.Registries;
import net.minecraft.screen.slot.SlotActionType;
import net.minecraft.text.Text;
import net.minecraft.util.hit.EntityHitResult;
import net.minecraft.util.math.MathHelper;
import pl.pvp.recorder.mixin.KeyBindingAccessor;
import pl.pvp.recorder.mixin.MinecraftClientAccessor;

import java.io.BufferedReader;
import java.io.BufferedWriter;
import java.io.IOException;
import java.io.InputStreamReader;
import java.io.OutputStreamWriter;
import java.net.InetSocketAddress;
import java.net.Socket;
import java.nio.charset.StandardCharsets;
import java.util.Set;
import java.util.concurrent.BlockingQueue;
import java.util.concurrent.LinkedBlockingQueue;
import java.util.concurrent.TimeUnit;

/**
 * Optional client-side auto-battle for duel matches detected by MatchDetector.
 *
 * Enabled only for accounts listed in RecorderConfig.autoBattleAccounts. The client sends the same
 * pvprecorder-v2 tick observation the recorder writes (p / inv / near / ui / world) to the Python policy
 * server (seq.play_bot, default 127.0.0.1:25598), and applies the returned 10 action heads as human input:
 * movement keys, jump/sprint/sneak, left/right button edges, camera bins, hotbar slot and inventory swaps.
 * While a match is controlled by this class, RecorderManager refuses to record it. With the ESC/pause menu
 * open (also opened automatically when the window loses focus) the controller keeps working: movement,
 * aim, hotbar and inventory swaps act directly, and left/right clicks call the vanilla doAttack/doItemUse.
 *
 * Manual FFA: for the same bot accounts, middle-clicking a player starts a policy session against that
 * player (not a chat match); middle-clicking again stops it. Chat-detected duels are not affected by
 * the middle-click toggle and keep their own start/end handling.
 */
public final class AutoBattle {
    private static final float[] YAW_BINS = {-45, -30, -20, -12, -6, -3, -1, 0, 1, 3, 6, 12, 20, 30, 45};
    private static final float[] PITCH_BINS = {-20, -10, -5, -2, 0, 2, 5, 10, 20};
    private static final Set<String> ALLOWED_MODES = Set.of("sword", "shield_axe", "buhc");
    private static final int MAX_OUTBOUND_WARN = 40;
    private static final long INVITE_TTL_MS = 4000;

    private static final BlockingQueue<Outbound> OUTBOUND = new LinkedBlockingQueue<>();
    private static final TickSampler.State STATE = new TickSampler.State();

    private static volatile boolean controlling;
    private static volatile boolean connected;
    private static volatile int sessionGen;
    private static volatile MatchDetector.MatchInfo match;
    private static volatile String status = "idle";
    private static volatile Socket activeSocket;

    private static int tickIndex;
    private static int obsSeq;
    private static long startedAtMs;
    private static volatile Action pendingAction;
    private static int lastAppliedActionId;
    private static boolean useHeld;
    private static boolean attackHeld;
    private static int manualAttackCooldown;
    private static boolean keysDirty;
    private static boolean lastPauseScreen;
    private static volatile boolean resetKeysPending;
    private static volatile String pendingInviteKit;
    private static volatile long pendingInviteAtMs;
    private static volatile String pendingAcceptCommand;
    private static volatile String pendingHitOpponent;
    private static volatile boolean manualSession;
    private static volatile String manualMode;
    private static volatile String manualOpponent;
    private static volatile long suppressPickBlockUntilMs;

    private static String registryItemsJson;
    private static String registryEffectsJson;

    private AutoBattle() {
    }

    private static final class Outbound {
        final int id;
        final String json;

        Outbound(int id, String json) {
            this.id = id;
            this.json = json;
        }
    }

    /** Immutable id + action pair, so the client thread never sees a mismatched id and action. */
    private static final class Action {
        final int id;
        final int[] heads;

        Action(int id, int[] heads) {
            this.id = id;
            this.heads = heads;
        }
    }

    /** True when this client is a configured bot account and auto-battle is switched on. */
    public static boolean isEnabledForCurrentUser() {
        if (!RecorderConfig.autoBattleMatches) {
            return false;
        }
        String user = PvpRecorderClient.username();
        if (user == null) {
            return false;
        }
        for (String name : RecorderConfig.autoBattleAccounts.split(",")) {
            if (user.equalsIgnoreCase(name.trim())) {
                return true;
            }
        }
        return false;
    }

    public static boolean isControlling() {
        return controlling;
    }

    /**
     * Middle-click on a player toggles a manual FFA fight for configured bot accounts. While a
     * chat-detected duel is running the click is left to vanilla (it must not stop that bot duel).
     * Returns true when the click was consumed and pick-block should be suppressed for this click.
     */
    public static synchronized boolean onMiddleClick(MinecraftClient mc) {
        if (mc == null || mc.player == null || mc.world == null || !isEnabledForCurrentUser()) {
            return false;
        }
        if (controlling) {
            if (!manualSession) {
                return false;
            }
            stopControl("middle_click");
            suppressPickBlockUntilMs = System.currentTimeMillis() + 250L;
            return true;
        }
        MatchDetector.MatchInfo active = MatchDetector.currentInfo();
        if (active != null && active.active) {
            return false;
        }
        Entity target = mc.targetedEntity;
        if (target == null && mc.crosshairTarget instanceof EntityHitResult hit) {
            target = hit.getEntity();
        }
        if (!(target instanceof PlayerEntity player) || player == mc.player) {
            return false;
        }
        KitClassifier.Detected detected = KitClassifier.detect(mc.player);
        String mode = detected != null ? detected.mode() : "unknown";
        // Must match TickSampler's near[].name, which also uses Entity.getName().getString().
        String opponent = player.getName().getString();
        beginManual(mc, mode, opponent);
        suppressPickBlockUntilMs = System.currentTimeMillis() + 250L;
        return true;
    }

    /** Consumed by the doItemPick mixin right after a middle-click that started/stopped a manual fight. */
    public static boolean consumeSuppressPickBlock() {
        if (System.currentTimeMillis() <= suppressPickBlockUntilMs) {
            suppressPickBlockUntilMs = 0;
            return true;
        }
        return false;
    }

    /**
     * Called from the client packet handler when the local bot is damaged by another player.
     * Only the configured trigger names (RecorderConfig.ffaHitTriggers, default "izwarm") start a
     * manual FFA session; the actual policy start is queued for the next client tick.
     */
    public static void onHitByPlayer(PlayerEntity attacker) {
        if (attacker == null || !isEnabledForCurrentUser() || controlling) {
            return;
        }
        MatchDetector.MatchInfo active = MatchDetector.currentInfo();
        if (active != null && active.active) {
            return;
        }
        String triggerName = attacker.getGameProfile() != null
                ? attacker.getGameProfile().name() : attacker.getName().getString();
        if (!matchesFfaHitTrigger(triggerName)) {
            return;
        }
        // Keep the same name source as TickSampler's near[] entries for strict target matching.
        pendingHitOpponent = attacker.getName().getString();
    }

    private static boolean matchesFfaHitTrigger(String name) {
        String triggers = RecorderConfig.ffaHitTriggers;
        if (triggers == null || triggers.isBlank()) {
            return false;
        }
        for (String trigger : triggers.split(",")) {
            trigger = trigger.trim();
            if (trigger.equals("*") || trigger.equalsIgnoreCase(name)) {
                return true;
            }
        }
        return false;
    }

    /**
     * GordonHim starts a duel from a clickable invite. For the configured bot account, remember the
     * kit and turn the "同意" click event into a chat command executed on the next client tick.
     * The recorder account is left alone (the human still accepts manually).
     */
    public static void onGordonHimMessage(Text message, String cleaned) {
        if (!isEnabledForCurrentUser()) {
            return;
        }
        String inviteKit = MatchDetector.gordonHimInviteKit(cleaned);
        if (inviteKit != null) {
            MatchDetector.MatchInfo active = MatchDetector.currentInfo();
            if (active != null && active.active) {
                return;
            }
            pendingInviteKit = inviteKit;
            pendingInviteAtMs = System.currentTimeMillis();
        }
        String kit = pendingInviteKit;
        if (kit == null) {
            return;
        }
        if (System.currentTimeMillis() - pendingInviteAtMs > INVITE_TTL_MS) {
            pendingInviteKit = null;
            return;
        }
        if (!cleaned.contains("同意") && !cleaned.contains("接受")) {
            return;
        }
        String mode = MatchDetector.mapKit(kit);
        if (!ALLOWED_MODES.contains(mode)) {
            PvpRecorderClient.LOG.info("[pvprecorder] GordonHim invite kit={} is not supported; not accepting", kit);
            pendingInviteKit = null;
            return;
        }
        MatchDetector.MatchInfo active = MatchDetector.currentInfo();
        if (controlling || (active != null && active.active)) {
            return;
        }
        String command = MatchDetector.findAcceptCommand(message);
        if (command == null || command.isBlank()) {
            PvpRecorderClient.LOG.warn("[pvprecorder] GordonHim invite has no clickable accept action");
            return;
        }
        if (command.startsWith("/")) {
            command = command.substring(1);
        }
        pendingAcceptCommand = command;
        pendingInviteKit = null;
        PvpRecorderClient.LOG.info("[pvprecorder] queued GordonHim duel accept (kit={}): /{}", kit, command);
    }

    /** True when this client is a configured bot (so the recorder must never auto-record a match on it). */
    public static boolean ownsMatch(MatchDetector.MatchInfo info) {
        return isEnabledForCurrentUser() && info != null;
    }

    /** Called for every detected match start. Returns true when this client handles the match as a bot. */
    public static synchronized boolean onMatchStart(MatchDetector.MatchInfo info) {
        if (!isEnabledForCurrentUser()) {
            return false;
        }
        stopControl("new_match");
        match = info;
        if (info != null) {
            PvpRecorderClient.LOG.info("[pvprecorder] auto-battle match: {}", info.summary());
            maybeBegin(info);
        }
        return true;
    }

    public static synchronized void onMatchInfoChanged(MatchDetector.MatchInfo info) {
        MatchDetector.MatchInfo m = match;
        if (m == null || info == null || m.epoch != info.epoch) {
            return;
        }
        if (!info.active) {
            stopControl("match_inactive");
            return;
        }
        maybeBegin(info);
    }

    public static synchronized void onMatchEnd(MatchDetector.MatchInfo info) {
        MatchDetector.MatchInfo m = match;
        if (m != null && info != null && m.epoch == info.epoch) {
            stopControl("match_end");
        }
    }

    private static void maybeBegin(MatchDetector.MatchInfo info) {
        if (controlling || info == null || !info.active || !isEnabledForCurrentUser()) {
            return;
        }
        if (info.mode == null || !ALLOWED_MODES.contains(info.mode)) {
            return;
        }
        MinecraftClient mc = MinecraftClient.getInstance();
        if (mc == null || mc.player == null || mc.world == null) {
            return;
        }
        begin(mc, info);
    }

    private static void begin(MinecraftClient mc, MatchDetector.MatchInfo info) {
        startSession(true);
        PvpRecorderClient.LOG.info("[pvprecorder] AUTO BATTLE start mode={} opponent={} policy={}:{}",
                info.mode, info.opponent, RecorderConfig.autoBattleHost, RecorderConfig.autoBattlePort);
    }

    private static void beginManual(MinecraftClient mc, String mode, String opponent) {
        stopControl("new_manual");
        manualMode = mode;
        manualOpponent = opponent;
        startSession(false);
        PvpRecorderClient.LOG.info("[pvprecorder] AUTO BATTLE (FFA) start mode={} opponent={} policy={}:{}",
                mode, opponent, RecorderConfig.autoBattleHost, RecorderConfig.autoBattlePort);
    }

    private static void startSession(boolean chatMatch) {
        sessionGen++;
        controlling = true;
        manualSession = !chatMatch;
        if (!chatMatch) {
            match = null;
        }
        connected = false;
        startedAtMs = System.currentTimeMillis();
        tickIndex = 0;
        obsSeq = 0;
        pendingAction = null;
        lastAppliedActionId = 0;
        useHeld = false;
        attackHeld = false;
        manualAttackCooldown = 0;
        lastPauseScreen = false;
        OUTBOUND.clear();
        STATE.reset();
        resetKeysPending = true;
        keysDirty = true;
        status = "connecting";
        int gen = sessionGen;
        Thread t = new Thread(() -> runWorker(gen), "pvprecorder-autobattle-" + gen);
        t.setDaemon(true);
        t.start();
    }

    /** Main thread: terminate control immediately, keys are released on the next client tick. */
    public static synchronized void stopControl(String reason) {
        boolean was = controlling;
        controlling = false;
        connected = false;
        pendingAction = null;
        lastPauseScreen = false;
        sessionGen++;
        OUTBOUND.clear();
        match = null;
        manualSession = false;
        manualMode = null;
        manualOpponent = null;
        pendingInviteKit = null;
        pendingInviteAtMs = 0;
        pendingAcceptCommand = null;
        pendingHitOpponent = null;
        Socket s = activeSocket;
        activeSocket = null;
        if (s != null) {
            try {
                s.close();
            } catch (IOException ignored) {
            }
        }
        if (was) {
            keysDirty = true;
            resetKeysPending = false;
            status = "idle";
            PvpRecorderClient.LOG.info("[pvprecorder] AUTO BATTLE stop: {} (ticks={})", reason, tickIndex);
        } else if (keysDirty) {
            resetKeysPending = false;
        }
    }

    /** Called at START_CLIENT_TICK: install the action for this tick before vanilla reads the key states. */
    public static void onStartTick(MinecraftClient mc) {
        if (mc == null || mc.player == null || mc.options == null) {
            return;
        }
        String acceptCommand = pendingAcceptCommand;
        boolean acceptedThisTick = false;
        if (acceptCommand != null) {
            pendingAcceptCommand = null;
            MatchDetector.MatchInfo active = MatchDetector.currentInfo();
            if (!controlling && (active == null || !active.active) && mc.player.networkHandler != null) {
                mc.player.networkHandler.sendChatCommand(acceptCommand);
                acceptedThisTick = true;
                PvpRecorderClient.LOG.info("[pvprecorder] accepted GordonHim duel request: /{}", acceptCommand);
            }
        }
        String hitOpponent = pendingHitOpponent;
        if (hitOpponent != null) {
            pendingHitOpponent = null;
            MatchDetector.MatchInfo active = MatchDetector.currentInfo();
            if (!controlling && !acceptedThisTick && (active == null || !active.active)) {
                KitClassifier.Detected detected = KitClassifier.detect(mc.player);
                String mode = detected != null ? detected.mode() : "unknown";
                PvpRecorderClient.LOG.info("[pvprecorder] FFA auto-start: hit by {}", hitOpponent);
                beginManual(mc, mode, hitOpponent);
            }
        }
        if (!controlling) {
            if (keysDirty) {
                releaseAll(mc, false);
            }
            return;
        }
        if (resetKeysPending) {
            releaseAll(mc, true);
            resetKeysPending = false;
        }
        boolean pauseScreen = mc.currentScreen instanceof GameMenuScreen;
        if (mc.currentScreen != null && !pauseScreen) {
            // Other screens swallow the synthetic keys; drop them instead of leaving movement stuck.
            manualAttackCooldown = 0;
            lastPauseScreen = false;
            if (keysDirty) {
                releaseAll(mc, false);
            }
            return;
        }
        if (pauseScreen) {
            if (!lastPauseScreen) {
                PvpRecorderClient.LOG.info("[pvprecorder] auto-battle continues behind the pause screen");
            }
            if (manualAttackCooldown > 0) {
                manualAttackCooldown--;
            }
        } else {
            if (lastPauseScreen) {
                // Screens force attackCooldown to 10000; clear that before vanilla input resumes.
                ((MinecraftClientAccessor) mc).pvprecorder$setAttackCooldown(0);
                PvpRecorderClient.LOG.info("[pvprecorder] pause screen closed; vanilla input resumed");
            }
            manualAttackCooldown = 0;
        }
        lastPauseScreen = pauseScreen;
        Action action = pendingAction;
        if (action != null && action.heads.length >= 10 && action.id > lastAppliedActionId) {
            try {
                applyAction(mc, action.heads);
            } catch (Throwable t) {
                PvpRecorderClient.LOG.warn("[pvprecorder] auto-battle action failed (ignored)", t);
            }
            lastAppliedActionId = action.id;
            pendingAction = null;
        }
    }

    /** Called at END_CLIENT_TICK: resolve an unknown kit and send this tick's observation. */
    public static void onEndTick(MinecraftClient mc) {
        if (mc == null) {
            return;
        }
        MatchDetector.MatchInfo info = MatchDetector.currentInfo();
        MatchDetector.MatchInfo m = match;
        boolean manual = manualSession;
        if (!manual && m != null && info != null && info.epoch == m.epoch && info.active && info.mode == null
                && mc.player != null) {
            try {
                KitClassifier.Detected detected = KitClassifier.detect(mc.player);
                if (detected != null && MatchDetector.applyMode(detected.mode(), detected.kit())) {
                    maybeBegin(info);
                }
            } catch (Throwable ignored) {
            }
        }
        if (!controlling) {
            return;
        }
        if (mc.player == null || mc.world == null) {
            stopControl("no_world");
            return;
        }
        if (!isEnabledForCurrentUser()) {
            stopControl("account_changed");
            return;
        }
        if (!manual && (info == null || !info.active || m == null || info.epoch != m.epoch)) {
            stopControl("match_over");
            return;
        }
        if (!connected) {
            return;
        }
        try {
            JsonObject obs = TickSampler.build(mc, tickIndex, STATE, null, null, true);
            obs.addProperty("type", "obs");
            int id = ++obsSeq;
            obs.addProperty("id", id);
            String opponent = manual ? manualOpponent : (m != null ? m.opponent : null);
            if (opponent != null && !opponent.isBlank()) {
                obs.addProperty("opponent", opponent);
            }
            OUTBOUND.add(new Outbound(id, obs.toString()));
            tickIndex++;
            if (tickIndex % 20 == 0 && OUTBOUND.size() > MAX_OUTBOUND_WARN) {
                PvpRecorderClient.LOG.warn("[pvprecorder] auto-battle is behind: {} observations queued", OUTBOUND.size());
            }
        } catch (Throwable t) {
            PvpRecorderClient.LOG.warn("[pvprecorder] auto-battle observation failed (ignored)", t);
        }
    }

    public static String hudText() {
        if (!isEnabledForCurrentUser()) {
            return null;
        }
        MatchDetector.MatchInfo m = match;
        if (controlling) {
            long sec = (System.currentTimeMillis() - startedAtMs) / 1000;
            boolean manual = manualSession;
            String mode = manual ? (manualMode != null ? manualMode : "ffa")
                    : (m != null && m.mode != null ? m.mode : "?");
            String opponent = manual ? manualOpponent : (m != null ? m.opponent : null);
            String opp = opponent != null ? "  vs " + opponent : "";
            return String.format("%s [%s]%s  %ds  %dt  %s", manual ? "BOT FFA" : "BOT FIGHT",
                    mode, opp, sec, tickIndex, connected ? "connected" : status);
        }
        if (m != null) {
            return "BOT: duel detected, waiting for kit / policy";
        }
        return "BOT: armed (duel auto-fight; middle-click a player = FFA)";
    }

    private static void runWorker(int gen) {
        int connectFailures = 0;
        while (controlling && gen == sessionGen) {
            Socket socket = null;
            try {
                socket = new Socket();
                socket.connect(new InetSocketAddress(RecorderConfig.autoBattleHost, RecorderConfig.autoBattlePort), 250);
                socket.setTcpNoDelay(true);
                activeSocket = socket;
                BufferedReader in = new BufferedReader(
                        new InputStreamReader(socket.getInputStream(), StandardCharsets.UTF_8));
                BufferedWriter out = new BufferedWriter(
                        new OutputStreamWriter(socket.getOutputStream(), StandardCharsets.UTF_8));
                sendLine(out, buildHello());
                sendLine(out, "{\"type\":\"reset\"}");
                status = "connected";
                connected = true;
                connectFailures = 0;
                PvpRecorderClient.LOG.info("[pvprecorder] auto-battle policy connected: {}:{}",
                        RecorderConfig.autoBattleHost, RecorderConfig.autoBattlePort);
                while (controlling && gen == sessionGen && !socket.isClosed()) {
                    Outbound obs = OUTBOUND.poll(100, TimeUnit.MILLISECONDS);
                    if (obs == null) {
                        continue;
                    }
                    sendLine(out, obs.json);
                    JsonObject resp = readResponse(in, obs.id);
                    if (resp == null) {
                        throw new IOException("policy closed the connection");
                    }
                    int[] action = parseAction(resp);
                    if (action != null && controlling && gen == sessionGen) {
                        pendingAction = new Action(obs.id, action);
                    }
                }
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
                break;
            } catch (Exception e) {
                if (controlling && gen == sessionGen) {
                    connectFailures++;
                    if (connectFailures <= 3 || connectFailures % 20 == 0) {
                        PvpRecorderClient.LOG.warn("[pvprecorder] auto-battle policy unavailable: {}",
                                e.getClass().getSimpleName() + ": " + e.getMessage());
                    }
                }
            } finally {
                connected = false;
                if (activeSocket == socket) {
                    activeSocket = null;
                }
                pendingAction = null;
                try {
                    if (socket != null) {
                        socket.close();
                    }
                } catch (IOException ignored) {
                }
            }
            if (controlling && gen == sessionGen) {
                status = "waiting_python";
                try {
                    Thread.sleep(250);
                } catch (InterruptedException e) {
                    Thread.currentThread().interrupt();
                    break;
                }
            }
        }
        if (gen == sessionGen && !controlling) {
            status = "idle";
        }
    }

    private static void sendLine(BufferedWriter out, String line) throws IOException {
        out.write(line);
        out.write('\n');
        out.flush();
    }

    private static JsonObject readResponse(BufferedReader in, int expectedId) throws IOException {
        while (true) {
            String line = in.readLine();
            if (line == null) {
                return null;
            }
            try {
                JsonObject o = JsonParser.parseString(line).getAsJsonObject();
                if (o.has("id") && o.get("id").getAsInt() != expectedId) {
                    continue;
                }
                if (o.has("a")) {
                    return o;
                }
            } catch (RuntimeException ignored) {
            }
        }
    }

    private static int[] parseAction(JsonObject resp) {
        try {
            JsonArray arr = resp.getAsJsonArray("a");
            if (arr == null || arr.size() < 10) {
                return null;
            }
            int[] a = new int[10];
            for (int i = 0; i < 10; i++) {
                a[i] = arr.get(i).getAsInt();
            }
            return a;
        } catch (RuntimeException e) {
            return null;
        }
    }

    private static String buildHello() {
        if (registryItemsJson == null) {
            JsonObject items = new JsonObject();
            for (Item item : Registries.ITEM) {
                int raw = Registries.ITEM.getRawId(item);
                items.addProperty(Integer.toString(raw), Registries.ITEM.getId(item).toString());
            }
            JsonObject effects = new JsonObject();
            for (StatusEffect effect : Registries.STATUS_EFFECT) {
                int raw = Registries.STATUS_EFFECT.getRawId(effect);
                effects.addProperty(Integer.toString(raw), Registries.STATUS_EFFECT.getId(effect).toString());
            }
            registryItemsJson = items.toString();
            registryEffectsJson = effects.toString();
        }
        String bot = PvpRecorderClient.username();
        return "{\"type\":\"hello\",\"bot\":\"" + bot + "\",\"items\":" + registryItemsJson
                + ",\"effects\":" + registryEffectsJson + "}";
    }

    // ---- action execution (same semantics as pvpbot26 NeuralBridge, applied the human-client way) ----

    private static void applyAction(MinecraftClient mc, int[] a) {
        ClientPlayerEntity p = mc.player;
        GameOptions opt = mc.options;
        boolean pauseScreen = mc.currentScreen instanceof GameMenuScreen;
        int move = MathHelper.clamp(a[0], 0, 8);
        int fwd = move / 3 - 1;
        int strafe = move % 3 - 1;

        // Inventory swap first, so a same-tick hotbar selection can pick the swapped-in item.
        if (a[9] >= 1) {
            invMove(mc, a[9]);
        }
        opt.forwardKey.setPressed(fwd > 0);
        opt.backKey.setPressed(fwd < 0);
        opt.leftKey.setPressed(strafe > 0);
        opt.rightKey.setPressed(strafe < 0);
        opt.jumpKey.setPressed(a[1] == 1);
        opt.sprintKey.setPressed(a[2] == 1);
        opt.sneakKey.setPressed(a[4] == 1);

        // Aim and item slot before the direct attack/use calls below, so they use this tick's target and item.
        float yaw = MathHelper.wrapDegrees(p.getYaw() + YAW_BINS[MathHelper.clamp(a[5], 0, YAW_BINS.length - 1)]);
        float pitch = MathHelper.clamp(p.getPitch() + PITCH_BINS[MathHelper.clamp(a[6], 0, PITCH_BINS.length - 1)],
                -90f, 90f);
        p.setYaw(yaw);
        p.setPitch(pitch);
        int slot = a[7];
        if (slot >= 1 && slot <= 9) {
            selectSlot(p, slot - 1);
        }

        boolean attack = a[3] == 1;
        boolean attackEdge = attack && !attackHeld;

        int right = a[8];
        boolean useEdge = right == 1 && !useHeld;
        if (right == 1) {
            useHeld = true;
        } else if (right == 2) {
            useHeld = false;
        }
        opt.useKey.setPressed(useHeld);

        if (!pauseScreen) {
            opt.attackKey.setPressed(attack);
            if (attackEdge) {
                press(opt.attackKey);
            }
            if (useEdge) {
                press(opt.useKey);
            }
        } else {
            // Do not leave attackKey pressed: with a screen open vanilla forces attackCooldown to 10000
            // and only handleBlockBreaking(false) clears it after the screen closes.
            opt.attackKey.setPressed(false);
            applyPauseScreenInput(mc, p, attackEdge, useEdge);
        }
        attackHeld = attack;
        keysDirty = true;
    }

    /**
     * With the ESC menu open the client skips handleInputEvents, so replicate its left/right-click part here.
     * Movement, aim, hotbar and inventory actions are already applied directly and keep working behind the menu.
     */
    private static void applyPauseScreenInput(MinecraftClient mc, ClientPlayerEntity p,
                                              boolean attackEdge, boolean useEdge) {
        if (p.isUsingItem()) {
            if (!useHeld && mc.interactionManager != null) {
                mc.interactionManager.stopUsingItem(p);
            }
            // Like vanilla: left-click presses while an item is in use are swallowed.
            return;
        }
        if (mc.interactionManager == null) {
            return;
        }
        mc.gameRenderer.updateCrosshairTarget(0f);
        MinecraftClientAccessor acc = (MinecraftClientAccessor) mc;
        if (attackEdge && manualAttackCooldown <= 0) {
            int savedCooldown = acc.pvprecorder$getAttackCooldown();
            acc.pvprecorder$setAttackCooldown(0);
            boolean attacked = acc.pvprecorder$doAttack();
            acc.pvprecorder$setAttackCooldown(savedCooldown);
            if (attacked) {
                manualAttackCooldown = 10;
            }
        }
        if (useEdge || (useHeld && acc.pvprecorder$getItemUseCooldown() == 0)) {
            acc.pvprecorder$doItemUse();
        }
    }

    private static void selectSlot(ClientPlayerEntity p, int idx) {
        if (p.getInventory().getSelectedSlot() == idx) {
            return;
        }
        p.getInventory().setSelectedSlot(idx);
        if (p.networkHandler != null) {
            p.networkHandler.sendPacket(new UpdateSelectedSlotC2SPacket(idx));
        }
    }

    private static void invMove(MinecraftClient mc, int code) {
        int c = code - 1;
        int src = c / 9;
        int dst = c % 9;
        if (src < 0 || src >= 36 || dst < 0 || dst >= 9 || src == dst) {
            return;
        }
        if (mc.interactionManager == null || mc.player == null) {
            return;
        }
        // PlayerScreenHandler slots 9..35 = main inventory, 36..44 = hotbar. A SWAP click with button=dst
        // is exactly the vanilla "hover an item and press hotbar key dst" action.
        int handlerSlot = src < 9 ? 36 + src : src;
        mc.interactionManager.clickSlot(mc.player.playerScreenHandler.syncId, handlerSlot, dst,
                SlotActionType.SWAP, mc.player);
    }

    private static void press(KeyBinding kb) {
        KeyBindingAccessor acc = (KeyBindingAccessor) kb;
        acc.pvprecorder$setTimesPressed(acc.pvprecorder$getTimesPressed() + 1);
    }

    private static void releaseAll(MinecraftClient mc, boolean resetSlot) {
        GameOptions opt = mc.options;
        if (opt != null) {
            opt.forwardKey.setPressed(false);
            opt.backKey.setPressed(false);
            opt.leftKey.setPressed(false);
            opt.rightKey.setPressed(false);
            opt.jumpKey.setPressed(false);
            opt.sprintKey.setPressed(false);
            opt.sneakKey.setPressed(false);
            opt.attackKey.setPressed(false);
            opt.useKey.setPressed(false);
            KeyBindingAccessor attack = (KeyBindingAccessor) opt.attackKey;
            attack.pvprecorder$setTimesPressed(0);
            KeyBindingAccessor use = (KeyBindingAccessor) opt.useKey;
            use.pvprecorder$setTimesPressed(0);
        }
        useHeld = false;
        attackHeld = false;
        manualAttackCooldown = 0;
        keysDirty = false;
        if (mc.interactionManager != null && mc.player != null && mc.player.isUsingItem()) {
            mc.interactionManager.stopUsingItem(mc.player);
        }
        if (resetSlot && mc.player != null) {
            selectSlot(mc.player, 0);
        }
    }
}
