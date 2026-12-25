package pl.pvp.recorder;

import net.minecraft.text.ClickEvent;
import net.minecraft.text.Style;
import net.minecraft.text.Text;

import java.util.Locale;
import java.util.Optional;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Auto-detects duel matches from server chat.
 *
 * mcbi.top: "比赛开始!" followed by "A vs B", "| 装备: UHC/盾斧/击剑", "| 竞技场: ...";
 *           end "比赛结束" / "对局结束", "| 胜利者: ...", "| 比赛时长: ...".
 *
 * cntier.club: "Round 1 starts!" starts the duel, each round may announce a ready player
 *              ("X is ready") and end with "Round N [View inventory]"; the duel ends with
 *              "A 3 – 2 B [View inventory]".
 *
 * cnpvp.top (CNPVP): "X 加入房间（N 队）" gives the players in the room, "开始！" starts the
 *              match (the optional "全员准备，立即开始" line is used as an earlier start signal
 *              when the server sends it), "X 获胜" records the winner and "对局结束" ends it.
 *              Queue messages ("已加入 uhc", "已加入 盾斧") are only a kit fallback; the mode is
 *              inferred from the inventory because several queues can be joined at once.
 *
 * gordonhim.com (GordonHim): "X 向你发送了 <Kit> 决斗请求" is the invite; a "决斗游戏"
 *              scoreboard block announces "比分", "套装" and "对手", followed by
 *              "你的对手是 X" and the "回合将在 N 秒后开始" countdown. The actual round starts
 *              at the decorated "★ ... ★" line. Each round ends either with the match result
 *              ("你获得了胜利" / "你在这场决斗落败"), the round result ("回合获胜 X" /
 *              "回合失败 X"), a new "比分" block, or "正在传送至大厅"; every round is its own
 *              recording epoch (tick counter restarts at 0).
 *
 * singleplayer (Bot test arena): "[Arena] <kit> 就绪：..." starts a duel against Bot1 once the kit is
 *              handed out, and "[Arena] 对局结束：..." closes it. Auto recording is additionally
 *              gated by the floor lever switch (see {@link LeverSwitch}).
 */
public final class MatchDetector {
    public static final class MatchInfo {
        public final int epoch;
        public final long startedAtMs;
        public final String self;
        public String opponent;
        public String kit;
        public String arena;
        public String mode;      // sword / shield_axe / buhc / raw kit name
        public String winner;
        public String durationText;
        public boolean active = true;

        MatchInfo(int epoch, long startedAtMs, String self) {
            this.epoch = epoch;
            this.startedAtMs = startedAtMs;
            this.self = self;
        }

        public synchronized String summary() {
            return "mode=" + mode + " kit=" + kit + " opponent=" + opponent + " arena=" + arena;
        }
    }

    private static final Pattern VS = Pattern.compile("^\\s*(\\S+)\\s+vs\\s+(\\S+)\\s*$");
    private static final Pattern MATCH_FOUND = Pattern.compile("匹配成功.*?对手[:：]\\s*(\\S+)\\s*\\|\\s*模式[:：]\\s*(\\S+)");
    private static final Pattern CN_ROUND_START = Pattern.compile(
            "^[\\s\\uE000-\\uF8FF]*(?:\\u2709\\s*)?Round\\s+(\\d+)\\s+starts?[\\s!]*$",
            Pattern.CASE_INSENSITIVE);
    private static final Pattern CN_READY = Pattern.compile(
            "^[\\s\\uE000-\\uF8FF]*(?:\\u2714|\\u2713)[\\s\\uE000-\\uF8FF]*([A-Za-z0-9_]{1,16})\\s+is\\s+ready[\\s!]*$",
            Pattern.CASE_INSENSITIVE);
    private static final Pattern CN_ARENA_ENTRY = Pattern.compile(
            "^[\\s\\uE000-\\uF8FF]*After\\s+entering\\s+the\\s+arena", Pattern.CASE_INSENSITIVE);
    private static final Pattern CN_ROUND_END = Pattern.compile(
            "^[\\s\\uE000-\\uF8FF]*Round\\s+(\\d+)\\s*\\[View inventory\\]\\s*$",
            Pattern.CASE_INSENSITIVE);
    private static final Pattern CN_FINAL_SCORE = Pattern.compile(
            "^[\\s\\uE000-\\uF8FF]*([A-Za-z0-9_]{1,16})\\s+(\\d+)\\s*[–—\\-]\\s*(\\d+)[\\s\\uE000-\\uF8FF]+([A-Za-z0-9_]{1,16})\\s*\\[View inventory\\]\\s*$",
            Pattern.CASE_INSENSITIVE);
    // cntier announces the queued kit in chat ("Joined the Axe queue.", "Axe have successfully matched ...").
    private static final Pattern CN_QUEUE_JOIN = Pattern.compile(
            "Joined the\\s+(.+?)\\s+queue", Pattern.CASE_INSENSITIVE);
    private static final Pattern CN_QUEUE_MATCH = Pattern.compile(
            "([A-Za-z0-9_]+)\\s+have\\s+successfully\\s+matched\\s+with\\s+an\\s+opponent",
            Pattern.CASE_INSENSITIVE);
    // cntier duel invite: "Player iamYumecha challenged you to a first-to-2 Spear Mace duel."
    // This is the only kit hint for invited duels (no queue line is sent), so it must overwrite any
    // kit remembered from an earlier queue/duel.
    private static final Pattern CN_DUEL_CHALLENGE = Pattern.compile(
            "^[\\s\\uE000-\\uF8FF]*(?:\\u2709\\s*)?Player\\s+([A-Za-z0-9_]{1,16})\\s+challenged\\s+you\\s+to\\s+a\\s+first-to-(\\d+)\\s+(.+?)\\s+duel\\.?\\s*$",
            Pattern.CASE_INSENSITIVE);
    private static final Pattern CNPVP_KIT_JOIN = Pattern.compile("^已加入\\s*(.+?)\\s*$");
    private static final Pattern CNPVP_ROOM_JOIN = Pattern.compile(
            "^(.{1,16}?)\\s+加入房间\\s*[（(]\\s*(\\d+)\\s*队\\s*[）)]\\s*$");
    private static final Pattern CNPVP_READY = Pattern.compile(
            "^[\\s\\uE000-\\uF8FF]*全员准备[，,]?\\s*立即开始[!！]?\\s*$");
    private static final Pattern CNPVP_START = Pattern.compile(
            "^[\\s\\uE000-\\uF8FF]*开始[!！]?\\s*$");
    private static final Pattern CNPVP_WIN = Pattern.compile(
            "^[\\s\\uE000-\\uF8FF]*(\\S{1,16})\\s+获胜\\s*$");
    private static final Pattern CNPVP_END = Pattern.compile(
            "^[\\s\\uE000-\\uF8FF]*对局结束\\s*$");
    // mcbi team duel (party-internal training): 团队决斗开始! / 队伍1: X的队伍 (1人) / 团队决斗结束
    private static final Pattern MCBI_TEAM_START = Pattern.compile("(?:团队|队伍|队内)(?:决斗|竞技|训练)开始");
    private static final Pattern MCBI_TEAM_END = Pattern.compile("(?:团队|队伍|队内)(?:决斗|竞技|训练)结束");
    private static final Pattern MCBI_TEAM_LINE = Pattern.compile(
            "^队伍\\s*([12])\\s*[:：]\\s*(.+?)\\s*[\\(（]\\s*(\\d+)\\s*人\\s*[\\)）]\\s*$");
    // GordonHim (gordonhim.com)
    private static final Pattern GORDONHIM_INVITE = Pattern.compile(
            "^(.{1,16}?)\\s+向你发送了\\s+(.+?)\\s+决斗请求\\s*$");
    private static final Pattern GORDONHIM_KIT = Pattern.compile(
            "^.*?套装\\s*[:：]\\s*(.+?)\\s*$");
    private static final Pattern GORDONHIM_OPPONENT = Pattern.compile(
            "^.*?你的对手是\\s*(.+?)\\s*$");
    private static final Pattern GORDONHIM_OPPONENT_LABEL = Pattern.compile(
            "^.*?对手\\s*[:：]\\s*(.+?)\\s*$");
    private static final Pattern GORDONHIM_SCORE = Pattern.compile(
            "^.*?比分\\s*[:：]\\s*(\\d+)\\s*[-–—]\\s*(\\d+)\\s*$");
    private static final Pattern GORDONHIM_ROUND_WIN = Pattern.compile(
            "^.*?回合\\s*获胜\\s+([A-Za-z0-9_]{1,16})");
    private static final Pattern GORDONHIM_ROUND_LOSE = Pattern.compile(
            "^.*?回合\\s*失败\\s+([A-Za-z0-9_]{1,16})");
    private static final Pattern USERNAME_TOKEN = Pattern.compile("[A-Za-z0-9_]{1,16}");
    /** Arena tag written into MatchInfo.arena for duels in the singleplayer Bot test map. */
    public static final String SINGLEPLAYER_ARENA = "singleplayer_bot_arena";
    private static final String SINGLEPLAYER_OPPONENT = "Bot1";
    private static volatile String server = "";
    private static MatchInfo current;
    private static String pendingOpponent;
    private static String pendingMode;
    private static String pendingKit;
    private static boolean startedFromArena;
    private static boolean cnpvpSelfInRoom;
    private static boolean cnpvpStartedFromReady;
    private static boolean gordonHimPrepared;
    // cntier: wait for both ready lines after "Round N starts!" / arena entry before recording
    private static boolean cntierArmed;
    private static boolean cntierSelfReady;
    private static boolean cntierOppReady;
    private static long cntierSelfReadyAtMs;
    /** True once the final score line closed a cntier duel; its kit must not carry into the next one. */
    private static boolean cntierDuelEnded;
    private static String team1Name, team2Name;
    private static int team1Size, team2Size;
    private static int epoch = 0;

    private enum Action { NONE, START, INFO, END }

    private static final class Event {
        final Action action;
        final MatchInfo info;

        Event(Action action, MatchInfo info) {
            this.action = action;
            this.info = info;
        }
    }

    private static final Event NO_EVENT = new Event(Action.NONE, null);

    private MatchDetector() {
    }

    public static synchronized MatchInfo currentInfo() {
        return current;
    }

    /** Forgets the in-progress duel; call when the connection ends. */
    public static synchronized void reset() {
        current = null;
        pendingOpponent = null;
        pendingMode = null;
        pendingKit = null;
        startedFromArena = false;
        cnpvpSelfInRoom = false;
        cnpvpStartedFromReady = false;
        gordonHimPrepared = false;
        cntierDuelEnded = false;
        clearCntierAttempt();
        clearTeams();
    }

    private static void clearCntierAttempt() {
        cntierArmed = false;
        cntierSelfReady = false;
        cntierOppReady = false;
        cntierSelfReadyAtMs = 0;
    }

    /** Arms a cntier round window, carrying the previous round's kit over (same duel, next round). */
    private static void armCntierAttempt() {
        armCntierAttempt(true);
    }

    /**
     * Arms a cntier round window; recording starts only once both players are ready.
     * {@code inheritFromCurrent} must be false for a brand-new duel (arena entry): the previous
     * duel's kit/mode must never leak into a new duel whose kit is not announced in chat.
     */
    private static void armCntierAttempt(boolean inheritFromCurrent) {
        cntierArmed = true;
        cntierSelfReady = false;
        cntierOppReady = false;
        cntierSelfReadyAtMs = 0;
        if (inheritFromCurrent && current != null && !cntierDuelEnded) {
            if (pendingOpponent == null) {
                pendingOpponent = current.opponent;
            }
            if (pendingKit == null) {
                pendingKit = current.kit;
            }
            if (pendingMode == null) {
                pendingMode = current.mode;
            }
        }
    }

    private static Event startCntierMatch(String self) {
        epoch++;
        MatchInfo mi = new MatchInfo(epoch, System.currentTimeMillis(), self);
        if (pendingOpponent != null) {
            mi.opponent = pendingOpponent;
            pendingOpponent = null;
        }
        if (pendingKit != null) {
            mi.kit = pendingKit;
            pendingKit = null;
        }
        if (pendingMode != null) {
            mi.mode = pendingMode;
            pendingMode = null;
        }
        current = mi;
        clearCntierAttempt();
        cntierDuelEnded = false;
        startedFromArena = false;
        return new Event(Action.START, mi);
    }

    private static void clearTeams() {
        team1Name = null;
        team2Name = null;
        team1Size = 0;
        team2Size = 0;
    }

    /** Lower-cased server address of the current connection (e.g. "cntier.club"). */
    public static void setServer(String address) {
        String s = address == null ? "" : address.toLowerCase(Locale.ROOT);
        if (!s.equals(server)) {
            server = s;
            synchronized (MatchDetector.class) {
                pendingOpponent = null;
                pendingMode = null;
                pendingKit = null;
                startedFromArena = false;
                cnpvpSelfInRoom = false;
                cnpvpStartedFromReady = false;
                gordonHimPrepared = false;
                cntierDuelEnded = false;
                clearCntierAttempt();
                clearTeams();
            }
        }
    }

    private static boolean isCntier() {
        return server.contains("cntier");
    }

    private static boolean isCnpvp() {
        return server.contains("cnpvp");
    }

    private static boolean isMcbi() {
        return server.contains("mcbi");
    }

    private static boolean isGordonHim() {
        return server.contains("gordonhim");
    }

    private static boolean isSingleplayer() {
        return server.equals("singleplayer");
    }

    /** True for a duel detected in the singleplayer Bot test arena. */
    public static boolean isSingleplayerArena(MatchInfo info) {
        return info != null && SINGLEPLAYER_ARENA.equals(info.arena);
    }

    /** Thread-safe: state is mutated under the class lock, callbacks run outside it (no lock-order inversion). */
    public static void onChat(String raw, String self) {
        String s = clean(raw);
        if (s.isEmpty()) {
            return;
        }
        Event ev;
        synchronized (MatchDetector.class) {
            if (isCntier()) {
                ev = onCntierChat(s, self);
            } else if (isCnpvp()) {
                ev = onCnpvpChat(s, self);
            } else if (isMcbi()) {
                ev = onMcbiChat(s, self);
            } else if (isGordonHim()) {
                ev = onGordonHimChat(s, self);
            } else if (isSingleplayer()) {
                ev = onSingleplayerChat(s, self);
            } else {
                // Only the explicitly supported servers / the singleplayer test arena are auto-recorded.
                ev = NO_EVENT;
            }
        }
        switch (ev.action) {
            case START -> RecorderManager.onMatchStart(ev.info);
            case INFO -> RecorderManager.onMatchInfoChanged();
            case END -> RecorderManager.onMatchEnd(ev.info);
            default -> {
            }
        }
    }

    private static Event onMcbiChat(String s, String self) {
        Matcher mf = MATCH_FOUND.matcher(s);
        if (mf.find()) {
            pendingOpponent = mf.group(1).trim();
            pendingMode = mapKit(mf.group(2).trim());
            return NO_EVENT;
        }
        Matcher teamLine = MCBI_TEAM_LINE.matcher(s);
        if (teamLine.matches()) {
            int idx = parseScore(teamLine.group(1));
            String name = teamLine.group(2).trim();
            int size = parseScore(teamLine.group(3));
            if (idx == 1) {
                team1Name = name;
                team1Size = size;
            } else if (idx == 2) {
                team2Name = name;
                team2Size = size;
            }
            return NO_EVENT;
        }
        if (isMcbiStart(s)) {
            epoch++;
            clearTeams();
            MatchInfo mi = new MatchInfo(epoch, System.currentTimeMillis(), self);
            if (pendingOpponent != null) {
                mi.opponent = pendingOpponent;
                mi.mode = pendingMode;
                pendingOpponent = null;
                pendingMode = null;
            }
            current = mi;
            return new Event(Action.START, mi);
        }
        if (current != null) {
            // These lines arrive after "团队决斗结束"/"比赛结束" has already marked the match inactive.
            String winner = mcbiWinner(s);
            if (winner != null) {
                current.winner = teamDisplay(winner);
                return new Event(Action.INFO, current);
            }
            if (s.contains("比赛时长:") || s.contains("比赛时长：")) {
                current.durationText = after(s, "比赛时长:");
                return new Event(Action.INFO, current);
            }
        }
        if (current != null && current.active) {
            Matcher m = VS.matcher(s);
            if (m.matches()) {
                String a = m.group(1), b = m.group(2);
                current.opponent = mcbiOpponent(a, b, self);
                return new Event(Action.INFO, current);
            } else if (s.contains("装备:") || s.contains("装备：")) {
                current.kit = after(s, "装备:");
                current.mode = mapKit(current.kit);
                return new Event(Action.INFO, current);
            } else if (s.contains("竞技场:") || s.contains("竞技场：")) {
                current.arena = after(s, "竞技场:");
                return new Event(Action.INFO, current);
            } else if (isMcbiEnd(s)) {
                current.active = false;
                return new Event(Action.END, current);
            }
        }
        return NO_EVENT;
    }

    private static boolean isMcbiStart(String s) {
        return s.contains("比赛开始") || MCBI_TEAM_START.matcher(s).find() || s.contains("训练开始");
    }

    private static boolean isMcbiEnd(String s) {
        return s.contains("比赛结束") || s.contains("对局结束") || MCBI_TEAM_END.matcher(s).find()
                || s.contains("训练结束");
    }

    private static String mcbiWinner(String s) {
        if (s.contains("胜利者")) {
            return after(s, "胜利者:");
        }
        if (s.contains("获胜者")) {
            return after(s, "获胜者:");
        }
        if (s.contains("胜利队伍")) {
            return after(s, "胜利队伍:");
        }
        if (s.contains("获胜队伍")) {
            return after(s, "获胜队伍:");
        }
        return null;
    }

    /** Team names on mcbi look like "X的队伍"; a one-player team is represented by X itself. */
    private static String teamBase(String team) {
        if (team == null) {
            return null;
        }
        int i = team.lastIndexOf("的队伍");
        return i > 0 ? team.substring(0, i) : null;
    }

    private static String teamDisplay(String team) {
        if (team == null) {
            return null;
        }
        String base = teamBase(team);
        if (base == null) {
            return team;
        }
        int size = team.equals(team1Name) ? team1Size : team.equals(team2Name) ? team2Size : 0;
        return size == 1 ? base : team;
    }

    private static String mcbiOpponent(String a, String b, String self) {
        if (a.equalsIgnoreCase(self)) {
            return b;
        }
        if (b.equalsIgnoreCase(self)) {
            return a;
        }
        String ab = teamBase(a);
        String bb = teamBase(b);
        if (ab != null && ab.equalsIgnoreCase(self)) {
            return teamDisplay(b);
        }
        if (bb != null && bb.equalsIgnoreCase(self)) {
            return teamDisplay(a);
        }
        return a;
    }

    private static Event onCnpvpChat(String s, String self) {
        Matcher kit = CNPVP_KIT_JOIN.matcher(s);
        if (kit.matches()) {
            String k = kit.group(1).trim();
            if (!k.isEmpty()) {
                pendingKit = k;
            }
            pendingOpponent = null;
            cnpvpSelfInRoom = false;
            return NO_EVENT;
        }

        Matcher room = CNPVP_ROOM_JOIN.matcher(s);
        if (room.matches()) {
            String who = room.group(1).trim();
            if (who.equalsIgnoreCase(self)) {
                cnpvpSelfInRoom = true;
            } else {
                pendingOpponent = who;
            }
            return NO_EVENT;
        }

        if (current != null && current.active) {
            Matcher win = CNPVP_WIN.matcher(s);
            if (win.matches()) {
                String winner = win.group(1).trim();
                if (winner.equalsIgnoreCase(current.winner)) {
                    return NO_EVENT;
                }
                current.winner = winner;
                return new Event(Action.INFO, current);
            }
        }

        boolean readyLine = CNPVP_READY.matcher(s).matches();
        boolean startLine = CNPVP_START.matcher(s).matches();
        if (readyLine || startLine) {
            if (!cnpvpSelfInRoom) {
                // A room this client did not join (e.g. still spectating the previous match).
                return NO_EVENT;
            }
            if (startLine && current != null && current.active && cnpvpStartedFromReady) {
                // "全员准备，立即开始" already started this match; "开始！" is its follow-up.
                cnpvpStartedFromReady = false;
                return NO_EVENT;
            }
            epoch++;
            MatchInfo mi = new MatchInfo(epoch, System.currentTimeMillis(), self);
            if (pendingOpponent != null) {
                mi.opponent = pendingOpponent;
                pendingOpponent = null;
            }
            if (pendingKit != null) {
                // Queue name as a fallback; the mode itself is resolved from the inventory.
                mi.kit = pendingKit;
                pendingKit = null;
            }
            pendingMode = null;
            current = mi;
            cnpvpStartedFromReady = readyLine && !startLine;
            return new Event(Action.START, mi);
        }

        if (current != null && current.active && s.contains("下一回合将在")) {
            // Round finished; the next round (if any) arrives as a new 开始！/全员准备 start line.
            current.active = false;
            cnpvpStartedFromReady = false;
            return new Event(Action.END, current);
        }
        if (current != null && current.active && CNPVP_END.matcher(s).matches()) {
            current.active = false;
            cnpvpStartedFromReady = false;
            cnpvpSelfInRoom = false;
            return new Event(Action.END, current);
        }
        return NO_EVENT;
    }

    private static Event onGordonHimChat(String s, String self) {
        Matcher invite = GORDONHIM_INVITE.matcher(s);
        if (invite.matches()) {
            if (current == null || !current.active) {
                String opponent = lastUsername(invite.group(1));
                String kit = invite.group(2).trim();
                if (opponent != null) {
                    pendingOpponent = opponent;
                }
                if (!kit.isEmpty()) {
                    pendingKit = kit;
                }
                gordonHimPrepared = true;
            }
            return NO_EVENT;
        }

        Matcher kit = GORDONHIM_KIT.matcher(s);
        if (kit.matches()) {
            String k = kit.group(1).trim();
            if (!k.isEmpty()) {
                pendingKit = k;
            }
            return NO_EVENT;
        }

        Matcher opponent = GORDONHIM_OPPONENT.matcher(s);
        if (opponent.matches()) {
            String name = lastUsername(opponent.group(1));
            if (name != null) {
                pendingOpponent = name;
            }
            if (current == null || !current.active) {
                gordonHimPrepared = true;
            }
            return NO_EVENT;
        }

        Matcher opponentLabel = GORDONHIM_OPPONENT_LABEL.matcher(s);
        if (opponentLabel.matches()) {
            String name = lastUsername(opponentLabel.group(1));
            if (name != null) {
                pendingOpponent = name;
            }
            if (current == null || !current.active) {
                gordonHimPrepared = true;
            }
            return NO_EVENT;
        }

        Matcher score = GORDONHIM_SCORE.matcher(s);
        if (score.matches()) {
            // The score block is printed at the start of every round; close the previous round here.
            gordonHimPrepared = true;
            if (current != null && current.active) {
                current.active = false;
                return new Event(Action.END, current);
            }
            return NO_EVENT;
        }

        if (s.contains("回合将在")) {
            gordonHimPrepared = true;
            if (current != null && current.active) {
                current.active = false;
                return new Event(Action.END, current);
            }
            return NO_EVENT;
        }

        if (s.contains("你获得了胜利") || s.contains("你在这场决斗落败")) {
            if (current != null && current.active) {
                current.winner = s.contains("你获得了胜利") ? self : current.opponent;
                current.active = false;
                gordonHimPrepared = false;
                return new Event(Action.END, current);
            }
            return NO_EVENT;
        }

        Matcher win = GORDONHIM_ROUND_WIN.matcher(s);
        if (win.find()) {
            String winner = win.group(1);
            boolean changed = current != null && !winner.equals(current.winner);
            if (changed) {
                current.winner = winner;
            }
            if (current != null && current.active) {
                current.active = false;
                gordonHimPrepared = false;
                return new Event(Action.END, current);
            }
            return changed ? new Event(Action.INFO, current) : NO_EVENT;
        }

        Matcher lose = GORDONHIM_ROUND_LOSE.matcher(s);
        if (lose.find()) {
            if (current != null && current.active) {
                String loser = lose.group(1);
                if (loser.equalsIgnoreCase(self)) {
                    current.winner = current.opponent;
                } else if (current.opponent != null && loser.equalsIgnoreCase(current.opponent)) {
                    current.winner = self;
                }
                current.active = false;
                gordonHimPrepared = false;
                return new Event(Action.END, current);
            }
            return NO_EVENT;
        }

        if (s.contains("正在传送至大厅")) {
            Event ev = NO_EVENT;
            if (current != null && current.active) {
                current.active = false;
                ev = new Event(Action.END, current);
            }
            // The match is over; do not carry its kit/opponent into the next duel.
            pendingOpponent = null;
            pendingKit = null;
            gordonHimPrepared = false;
            return ev;
        }

        // The countdown ends with a decorated start line such as "★ 决斗开始! ★".
        if (gordonHimPrepared && s.startsWith("★") && s.endsWith("★") && !s.contains("回合")) {
            epoch++;
            MatchInfo mi = new MatchInfo(epoch, System.currentTimeMillis(), self);
            if (pendingOpponent != null) {
                mi.opponent = pendingOpponent;
            }
            if (pendingKit != null) {
                mi.kit = pendingKit;
                mi.mode = mapKit(pendingKit);
            }
            current = mi;
            gordonHimPrepared = false;
            return new Event(Action.START, mi);
        }
        return NO_EVENT;
    }

    private static String lastUsername(String s) {
        if (s == null) {
            return null;
        }
        Matcher m = USERNAME_TOKEN.matcher(s);
        String last = null;
        while (m.find()) {
            last = m.group();
        }
        return last;
    }

    /** Returns the kit of a GordonHim duel request, or null when the line is not such a request. */
    public static String gordonHimInviteKit(String cleaned) {
        if (cleaned == null) {
            return null;
        }
        Matcher m = GORDONHIM_INVITE.matcher(cleaned);
        return m.matches() ? m.group(2).trim() : null;
    }

    /**
     * Finds the clickable "同意/接受" action of a GordonHim duel request line. The raw string
     * is useless for this because the command lives in the Text click event.
     */
    public static String findAcceptCommand(Text message) {
        if (message == null) {
            return null;
        }
        final String[] found = {null};
        final String[] fallback = {null};
        message.visit((style, text) -> {
            ClickEvent event = style.getClickEvent();
            String command = commandOf(event);
            if (command != null && !command.isBlank()) {
                if (text.contains("同意") || text.contains("接受")) {
                    found[0] = command;
                    return Optional.of(command);
                }
                // Some servers put the click on an icon while the "点击同意" text is plain.
                if (fallback[0] == null) {
                    fallback[0] = command;
                }
            }
            return Optional.empty();
        }, Style.EMPTY);
        return found[0] != null ? found[0] : fallback[0];
    }

    private static String commandOf(ClickEvent event) {
        if (event instanceof ClickEvent.RunCommand run) {
            return run.command();
        }
        if (event instanceof ClickEvent.SuggestCommand suggest) {
            return suggest.command();
        }
        return null;
    }

    /**
     * Singleplayer Bot test arena (datapack bot_control):
     *   "[Arena] <kit label> 就绪：按 1 选中主武器，..." - kit handed out, both sides teleported, model reset;
     *   "[Arena] 对局结束：..." - one side died (winner is named in the line).
     */
    private static Event onSingleplayerChat(String s, String self) {
        if (!s.contains("[Arena]")) {
            return NO_EVENT;
        }
        int ready = s.indexOf("就绪");
        if (ready > 0 && !s.contains("开始对局")) {
            String body = s.substring(s.indexOf("[Arena]") + "[Arena]".length()).trim();
            String label = body.substring(0, body.indexOf("就绪")).trim();
            epoch++;
            MatchInfo mi = new MatchInfo(epoch, System.currentTimeMillis(), self);
            mi.opponent = SINGLEPLAYER_OPPONENT;
            mi.kit = label;
            mi.mode = mapKit(label);
            mi.arena = SINGLEPLAYER_ARENA;
            current = mi;
            return new Event(Action.START, mi);
        }
        if (current != null && current.active && s.contains("对局结束")) {
            if (s.contains("你获胜") || s.contains("Bot1 死亡")) {
                current.winner = self;
            } else if (s.contains("Bot1 获胜") || s.contains("你死亡")) {
                current.winner = SINGLEPLAYER_OPPONENT;
            }
            current.active = false;
            return new Event(Action.END, current);
        }
        return NO_EVENT;
    }

    private static Event onCntierChat(String s, String self) {
        Matcher challenge = CN_DUEL_CHALLENGE.matcher(s);
        if (challenge.find()) {
            // Invited duels announce their kit only here ("first-to-2 Spear Mace duel"); always
            // replace any kit left over from a previous queue/duel.
            String who = challenge.group(1).trim();
            if (!who.isEmpty()) {
                pendingOpponent = who;
            }
            rememberQueuedKit(challenge.group(3));
            return NO_EVENT;
        }
        Matcher queue = CN_QUEUE_JOIN.matcher(s);
        if (queue.find()) {
            rememberQueuedKit(queue.group(1));
            return NO_EVENT;
        }
        Matcher matched = CN_QUEUE_MATCH.matcher(s);
        if (matched.find()) {
            rememberQueuedKit(matched.group(1));
            return NO_EVENT;
        }
        Matcher round = CN_ROUND_START.matcher(s);
        if (round.find()) {
            int roundNo;
            try {
                roundNo = Integer.parseInt(round.group(1));
            } catch (NumberFormatException e) {
                return NO_EVENT;
            }
            if (current != null && current.active) {
                return new Event(Action.INFO, current);
            }
            // Arm the round, but do not record yet: "Round N starts!" is followed by the arena teleport,
            // the ready-up countdown and both players' "is ready" lines. Only round 2+ belongs to the
            // same duel as the previous round and may inherit its kit.
            armCntierAttempt(roundNo > 1);
            return NO_EVENT;
        }

        if (CN_ARENA_ENTRY.matcher(s).find()) {
            // Round 1 of a duel has no "Round 1 starts!" line; the arena entry arms it. It also marks
            // the start of a new duel, so never carry the previous duel's kit over.
            if (current == null || !current.active) {
                if (!cntierArmed) {
                    armCntierAttempt(false);
                }
                startedFromArena = true;
            }
            return NO_EVENT;
        }

        Matcher ready = CN_READY.matcher(s);
        if (ready.find()) {
            String who = ready.group(1).trim();
            boolean isSelf = who.equalsIgnoreCase(self);
            if (current != null && current.active) {
                if (isSelf) {
                    return NO_EVENT;
                }
                if (!who.equalsIgnoreCase(current.opponent)) {
                    current.opponent = who;
                    return new Event(Action.INFO, current);
                }
                return NO_EVENT;
            }
            if (!cntierArmed) {
                // Recording may have started just before the first ready line; keep the attempt open.
                armCntierAttempt();
            }
            if (isSelf) {
                cntierSelfReady = true;
                cntierSelfReadyAtMs = System.currentTimeMillis();
            } else {
                pendingOpponent = who;
                cntierOppReady = true;
            }
            if (cntierSelfReady && cntierOppReady) {
                // The actual round begins once both sides are ready: start recording here, not at arena entry.
                return startCntierMatch(self);
            }
            return NO_EVENT;
        }

        if (current == null || !current.active) {
            // A round can end (e.g. somebody left) before both ready lines arrived; drop the armed attempt.
            if (CN_ROUND_END.matcher(s).find() || CN_FINAL_SCORE.matcher(s).find()) {
                clearCntierAttempt();
                startedFromArena = false;
            }
            return NO_EVENT;
        }
        Matcher score = CN_FINAL_SCORE.matcher(s);
        if (score.find()) {
            String a = score.group(1).trim();
            String b = score.group(4).trim();
            int sa = parseScore(score.group(2));
            int sb = parseScore(score.group(3));
            boolean selfIsA = a.equalsIgnoreCase(self);
            boolean selfIsB = b.equalsIgnoreCase(self);
            if (!selfIsA && !selfIsB) {
                // Broadcast of somebody else's duel.
                return NO_EVENT;
            }
            current.opponent = selfIsA ? b : a;
            if (sa == sb) {
                current.winner = null;
            } else if (sa > sb) {
                current.winner = a;
            } else {
                current.winner = b;
            }
            current.active = false;
            cntierDuelEnded = true;
            startedFromArena = false;
            clearCntierAttempt();
            return new Event(Action.END, current);
        }
        Matcher roundEnd = CN_ROUND_END.matcher(s);
        if (roundEnd.find()) {
            // Intermediate round end ("Round N [View inventory]"): close this round's recording.
            current.active = false;
            startedFromArena = false;
            clearCntierAttempt();
            return new Event(Action.END, current);
        }
        return NO_EVENT;
    }

    /**
     * Tick-driven fallback for cntier: if the local player is ready but the opponent's ready line never
     * arrives, start the recording after a grace period instead of missing the whole round.
     * Must be called from the client thread; the callback runs outside the detector lock.
     */
    public static void pollCntierPending(String self) {
        Event ev = NO_EVENT;
        synchronized (MatchDetector.class) {
            if (isCntier() && cntierArmed && cntierSelfReady
                    && (current == null || !current.active)
                    && cntierSelfReadyAtMs > 0
                    && System.currentTimeMillis() - cntierSelfReadyAtMs >= 15_000L) {
                ev = startCntierMatch(self);
            }
        }
        if (ev.action == Action.START) {
            RecorderManager.onMatchStart(ev.info);
        }
    }

    /** Uses a kit announced by the queue chat (cntier) as the next match's mode and kit. */
    private static void rememberQueuedKit(String kit) {
        String k = kit == null ? "" : kit.trim();
        if (k.isEmpty()) {
            return;
        }
        pendingKit = k;
        pendingMode = mapKit(k);
        cntierDuelEnded = false;
    }

    /**
     * Sets the mode/kit inferred from the local inventory (for servers that do not announce
     * the kit in chat, such as cntier.club).  Returns true when the stored info changed.
     */
    public static synchronized boolean applyMode(String mode, String kit) {
        if (current == null || !current.active || mode == null || mode.isBlank()) {
            return false;
        }
        String mapped = mapKit(mode);
        boolean changed = !mapped.equals(current.mode);
        current.mode = mapped;
        if (kit != null && !kit.isBlank()) {
            changed |= !kit.equals(current.kit);
            current.kit = kit;
        }
        return changed;
    }

    private static int parseScore(String s) {
        try {
            return Integer.parseInt(s);
        } catch (NumberFormatException e) {
            return 0;
        }
    }

    public static String mapKit(String kit) {
        if (kit == null) {
            return "unknown";
        }
        String k = kit.trim();
        String low = k.toLowerCase(Locale.ROOT);
        if (low.contains("uhc")) {
            return "buhc";
        }
        if (k.contains("盾斧") || low.equals("axe") || low.contains("shield_axe")
                || low.contains("shield axe") || (low.contains("shield") && low.contains("axe"))) {
            // GordonHim calls the shield-axe kit simply "Axe".
            return "shield_axe";
        }
        if (low.contains("nodebuff") || low.contains("no debuff") || low.contains("no_debuff")) {
            return "nodebuff";
        }
        if (low.contains("bedfight") || low.contains("bed fight") || low.contains("bed_fight")) {
            return "bed_fight";
        }
        if (low.contains("bedwars") || low.contains("bed wars") || low.contains("bed_wars")) {
            return "bed_war";
        }
        if (low.contains("sumo")) {
            return "sumo";
        }
        if (low.contains("boxing")) {
            return "boxing";
        }
        if (low.contains("archer")) {
            return "archer";
        }
        if (low.contains("topfight") || low.contains("top fight") || low.contains("top_fight")) {
            return "top_fight";
        }
        if (low.contains("mace")) {
            return "mace";
        }
        if (low.contains("crystal")) {
            return "crystal";
        }
        if (low.contains("sword") || k.contains("剑")) {
            return "sword";
        }
        return low.replaceAll("[^a-z0-9_]+", "_");
    }

    private static String after(String s, String key) {
        int i = s.indexOf(key);
        if (i < 0) {
            i = s.indexOf(key.replace(':', '：'));
        }
        if (i < 0) {
            return null;
        }
        String v = s.substring(i + key.length()).trim();
        while (v.startsWith("|") || v.startsWith(":") || v.startsWith("：")) {
            v = v.substring(1).trim();
        }
        return v;
    }

    public static String clean(String raw) {
        if (raw == null) {
            return "";
        }
        String s = raw.replaceAll("§.", "");
        s = s.replaceAll("&#[0-9a-fA-F]{6}", "");
        s = s.replaceAll("&[0-9a-fk-orA-FK-OR]", "");
        s = s.replace("\uFFFD", "");
        s = s.replaceAll("[\\p{Cntrl}&&[^\\r\\n\\t]]", "");
        return s.trim();
    }
}
